"""Recompute archived objective-pilot metrics and validate the experimental export."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(ROOT / "experiments/neural_fulltrain_20261117"),
    str(ROOT / "experiments/neural_hypotheses_20261117"),
]
sys.path.insert(0, str(ROOT))
from compare import KEYS, SEEDS, checked_scores, independent_ensemble
from experiments.leader_pilots_20261118.assess import metrics_for, raw_validation


def verify(download, validation, template):
    report = json.loads((download / "objective-report.json").read_text())
    if report["state"] != "completed":
        raise ValueError("Expected a completed Kaggle pilot")
    keys, feeds = raw_validation(validation)
    stored = pl.read_parquet(download / "objective-per-feed.parquet").sort("feed_id")
    if not stored.select(feeds.columns).equals(feeds):
        raise ValueError("Official validation feed IDs or metadata disagree")
    for arm in ("control", "ndcg", "expanded"):
        expanded = arm == "expanded"
        eligible_keys = keys.filter(~pl.col("tuning")) if expanded else keys
        eligible_feeds = feeds.filter(~pl.col("tuning")) if expanded else feeds
        frames = [
            checked_scores(
                download / f"runs/{arm}/seed-{seed}/validation_predictions.parquet",
                eligible_keys, labels=True,
            )
            for seed in SEEDS
        ]
        values = metrics_for(eligible_feeds, eligible_keys, independent_ensemble(frames))
        reference = stored.filter(~pl.col("tuning")) if expanded else stored
        np.testing.assert_allclose(values, reference[arm].to_numpy(), rtol=0, atol=1e-12)

    policy = pl.read_parquet(ROOT / "experiments/sid_next_item/segments/history-val.parquet").sort("feed_id")
    if not np.array_equal(policy["feed_id"].to_numpy(), stored["feed_id"].to_numpy()):
        raise ValueError("SID policy uses different feeds")
    use_sid = policy["slate_size"].is_between(51, 119).to_numpy()
    incumbent = np.where(use_sid, policy["deployment_behavioral"], policy["r02"])
    late = ~feeds["tuning"].to_numpy()
    checks = {
        "validation_feeds": len(feeds),
        "validation_candidate_rows": len(keys),
        "late_incumbent_ndcg": float(incumbent[late].mean()),
        "late_delta_to_incumbent": {
            arm: float((stored[arm].to_numpy() - incumbent)[late].mean())
            for arm in ("control", "ndcg", "expanded")
        },
    }
    if report["selected"]:
        selected = report["selected"]
        output = download / report["submission"]["file"]
        test = pl.read_parquet(template, columns=KEYS).with_columns(pl.all().cast(pl.Int64)).sort(KEYS)
        candidate = checked_scores(output, test)
        members = [
            checked_scores(download / f"runs/{selected}/seed-{seed}/submission.parquet", test)
            for seed in SEEDS
        ]
        np.testing.assert_array_equal(candidate["score"].to_numpy(), independent_ensemble(members))
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        if digest != report["submission"]["sha256"] or len(candidate) != 2904806:
            raise ValueError("Unexpected test key coverage or export hash")
        checks["candidate"] = {"file": output.name, "sha256": digest, "rows": len(candidate)}
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("download", type=Path)
    parser.add_argument("--validation", type=Path, default=Path("/tmp/avito-model-plan/real_val/impressions"))
    parser.add_argument("--template", type=Path, default=Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet"))
    args = parser.parse_args()
    print(json.dumps(verify(args.download, args.validation, args.template), indent=2))
