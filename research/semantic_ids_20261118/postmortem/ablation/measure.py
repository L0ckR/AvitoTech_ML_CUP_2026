"""Measure how the submitted SID member uses its trained prefix and history inputs."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PILOT = ROOT / "experiments/sid_pilot_20261118"
sys.path[:0] = [
    str(PILOT),
    str(ROOT / "experiments/neural_fulltrain_20261117"),
    str(ROOT),
]
from compare import ordinal, paired_bootstrap, per_feed_ndcg
from neural_data import FeedData
from sid_data import load_assets, sid_collate, wrap_sid_data
from sid_model import SIDRanker

RAW = Path("/tmp/avito-model-plan/real_val")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
SAVED = Path(
    "/tmp/avito-fulltrain/sid-results/sid-pilot/runs/semantic/validation_predictions.parquet"
)
NAMES = (
    "clean",
    "only_first_code",
    "only_full_prefix",
    "no_history_sid",
    "no_candidate_sid",
    "no_sid",
)


@torch.inference_mode()
def measure():
    torch.set_num_threads(4)
    ck = torch.load(
        ROOT / "solution/sid-prefix-pilot-20261118/checkpoints/semantic/model.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = SIDRanker(**ck["model_params"]).eval()
    model.load_state_dict(ck["state_dict"])
    only_full = copy.deepcopy(model)
    only_full.category.first_sid.weight.zero_()
    only_first = copy.deepcopy(model)
    only_first.category.full_sid.weight.zero_()

    source = sorted((RAW / "impressions").glob("*.parquet"))
    plain = FeedData(
        RAW,
        files=source,
        history_limit=ck["model_params"]["history_limit"],
        feature_names=ck["feature_names"],
        features=FEATURES,
        prior_table=ROOT / "solution/item_priors.parquet",
    )
    plain.set_normalization(ck["normalization"])
    data = wrap_sid_data(
        plain, "semantic", load_assets(PILOT / "sid_assets.npz"), source
    )
    ix = np.flatnonzero(plain.feeds["timestamp"].to_numpy() > 1790110848)
    ix = ix[
        np.lexsort(
            (np.diff(plain.offsets)[ix], np.diff(plain.history_offsets)[ix] // 16)
        )
    ]
    scores = {k: np.full(len(plain.keys), np.nan, dtype=np.float32) for k in NAMES}
    batch_size = 24
    for start in range(0, len(ix), batch_size):
        chosen = ix[start : start + batch_size]
        batch = sid_collate([data[i] for i in chosen])
        rows = np.concatenate(
            [np.arange(plain.offsets[i], plain.offsets[i + 1]) for i in chosen]
        )
        unknown = {
            k: torch.full_like(batch[k], -1) for k in ("history_sid", "candidate_sid")
        }
        variants = [
            (model, batch),
            (only_first, batch),
            (only_full, batch),
            (model, dict(batch, history_sid=unknown["history_sid"])),
            (model, dict(batch, candidate_sid=unknown["candidate_sid"])),
            (model, {**batch, **unknown}),
        ]
        for name, (network, inputs) in zip(NAMES, variants):
            scores[name][rows] = network(inputs)[~batch["candidate_padding"]].numpy()
        if start % (48 * batch_size) == 0:
            print(f"Scored {min(start + batch_size, len(ix))}/{len(ix)}", flush=True)
    flat = (
        plain.keys.with_columns(
            pl.Series("target", plain.targets.numpy().astype(np.int8)),
            *[pl.Series(k, s) for k, s in scores.items()],
        )
        .filter(pl.col("clean").is_finite())
        .sort("feed_id", "item_id")
    )
    if len(flat) != 662210 or any(
        not np.isfinite(flat[k].to_numpy()).all() for k in NAMES
    ):
        raise ValueError("Invalid validation predictions")
    raw_ref = pl.read_parquet(SAVED).sort("feed_id", "item_id")
    if not flat.select("feed_id", "item_id", "target").equals(
        raw_ref.select("feed_id", "item_id", "target")
    ):
        raise ValueError("Different keys/labels from Kaggle")
    feed, item, y = (flat[k].to_numpy() for k in ("feed_id", "item_id", "target"))
    ranks = {k: ordinal(feed, item, flat[k].to_numpy()) for k in NAMES}
    reference = ordinal(feed, item, raw_ref["score"].to_numpy())
    _, at, sizes = np.unique(feed, return_index=True, return_counts=True)
    top = reference == np.repeat(sizes, sizes)
    report = {
        "seed": 666,
        "checkpoint_epoch": ck["epoch"],
        "feeds": len(ix),
        "candidate_rows": len(flat),
        "top1_agreement_vs_kaggle": float(
            np.mean(ranks["clean"][top] == reference[top])
        ),
        "rank_agreement_vs_kaggle": float(np.mean(ranks["clean"] == reference)),
        "splits": {},
    }
    if report["top1_agreement_vs_kaggle"] < 0.995:
        raise ValueError(
            f"Frozen model did not reproduce the published order: {report}"
        )
    metrics = {k: per_feed_ndcg(feed, y, r)[1] for k, r in ranks.items()}
    metrics["kaggle"] = per_feed_ndcg(feed, y, reference)[1]
    per = pl.read_parquet(
        ROOT / "experiments/neural_fulltrain_20261117/comparison-r02/per_feed.parquet"
    ).sort("feed_id")
    np.testing.assert_array_equal(per["feed_id"], feed[at])
    for split, mask in (
        ("tune", per["tuning"].to_numpy()),
        ("late", ~per["tuning"].to_numpy()),
    ):
        report["splits"][split] = {
            "ndcg": {k: float(v[mask].mean()) for k, v in metrics.items()},
            "clean_minus_ablation": {
                k: paired_bootstrap(
                    (metrics["clean"] - metrics[k])[mask],
                    per["user_cluster"].to_numpy()[mask],
                )
                for k in NAMES[1:]
            },
        }
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                s: {
                    k: round(v["delta_ndcg"], 6)
                    for k, v in r["clean_minus_ablation"].items()
                }
                for s, r in report["splits"].items()
            }
        )
    )


if __name__ == "__main__":
    measure()
