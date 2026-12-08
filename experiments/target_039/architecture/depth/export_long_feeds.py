"""Export the exploratory two-layer continuation for test feeds of size 120 or larger."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from replay_pair import (
    GATE_RECEIPT, GATE_VAL, KEYS, RAW, ROOT, checked_scores, digest, gate_mask,
    holm, raw_validation, record, write_submission,
)

MIN_CANDIDATES = 120
FILE = "submission-depth2-long-feeds-120plus.parquet"
SOURCES = {
    "depth-039": ("depth2", "depth4"),
    "joint-039": ("sequential", "interleaved"),
    "density-039-v2": ("control", "density"),
}


def evaluate(archive, metadata):
    candidates, official = raw_validation(metadata)
    n = gate_mask(candidates)
    sid = pl.read_parquet(GATE_VAL).with_columns(pl.col("feed_id").cast(pl.Int64)).sort("feed_id")
    if not n["feed_id"].equals(official["feed_id"]) or not n["feed_id"].equals(sid["feed_id"]):
        raise ValueError("Metadata does not align with the gate validation feeds")
    incumbent = np.where(n["sid"], sid["deployment_behavioral"], sid["r02"])
    long = n["len"].to_numpy() >= MIN_CANDIDATES
    estimates = {}
    source_hashes = {}
    for pilot, arms in SOURCES.items():
        path = archive / pilot / "comparison/per_feed.parquet"
        per = pl.read_parquet(path).sort("feed_id")
        if not per.select("feed_id", "tuning", "user_cluster").equals(official.select("feed_id", "tuning", "user_cluster")):
            raise ValueError(f"Held-out feed metadata differs in {pilot}")
        np.testing.assert_allclose(per["r02"], sid["r02"], atol=1e-12, rtol=0)
        per = per.with_columns(pl.Series("incumbent", incumbent))
        source_hashes[pilot] = digest(path)
        for arm in arms:
            changed = np.where(long, per[f"ensemble_{arm}"], incumbent)
            frame = per.with_columns(pl.Series("policy", changed))
            estimates[arm] = {
                split: record(frame.filter(pl.col("tuning") == tuning), "incumbent", "policy")
                for split, tuning in (("tuning", True), ("late", False))
            }
    current = (*SOURCES["depth-039"], *SOURCES["joint-039"])
    adjusted = holm([max(r["p_signflip_two_sided"] for r in estimates[arm].values()) for arm in current])
    return {
        "stage": "exploratory_after_size_segment_analysis",
        "holdout_used_in_prior_experiments": True,
        "estimates_vs_incumbent": estimates,
        "holm_across_depth_and_joint_policies": dict(zip(current, adjusted.tolist())),
        "earlier_density_comparison": "Separate comparison across the same evaluation feeds, with no role in choosing the depth2 export.",
        "candidate_count_minimum": MIN_CANDIDATES,
        "source_per_feed_sha256": source_hashes,
        "sid_validation_sha256": digest(GATE_VAL),
    }


def export(archive, template, output, evaluation):
    receipt = json.loads(GATE_RECEIPT.read_text())
    incumbent = ROOT / receipt["local_artifact"]
    result = archive / "depth-039/comparison"
    report = json.loads((result / "report.json").read_text())
    arm = report["test"]["depth2"]
    alternative = result / arm["file"]
    if digest(incumbent) != receipt["local_sha256"] or digest(alternative) != arm["sha256"]:
        raise ValueError("Source submission hashes differ from the archived reports")
    keys = pl.read_parquet(template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if len(keys) != 2_904_806 or keys["feed_id"].n_unique() != 28_595:
        raise ValueError("Unexpected official test template coverage")
    counts = gate_mask(keys)["len"].to_numpy()
    long = counts >= MIN_CANDIDATES
    if long.sum() != 9_559:
        raise ValueError("Wrong test coverage for feeds with at least 120 candidates")
    active = np.repeat(long, counts)
    old, new = (checked_scores(path, keys)["score"].to_numpy() for path in (incumbent, alternative))
    scores = np.where(active, new, old)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        directory = Path(scratch)
        artifact = directory / FILE
        write_submission(keys.with_columns(pl.Series("score", scores)), template, artifact)
        rebuilt = checked_scores(artifact, keys)
        np.testing.assert_array_equal(rebuilt["score"], scores)
        if rebuilt.select(pl.struct("feed_id", "score").n_unique()).item() != len(keys):
            raise ValueError("Submission has duplicate ranks within a test feed")
        manifest = {
            "status": "experimental",
            "candidate": FILE,
            "test_feeds": len(counts),
            "test_feeds_using_depth2": int(long.sum()),
            "test_candidate_keys": len(keys),
            "changed_test_candidate_ranks": int((scores != old).sum()),
            "source_sha256": {"incumbent": receipt["local_sha256"], "depth2_ensemble": arm["sha256"]},
            "sha256": digest(artifact),
            "validation": evaluation,
            "public_ndcg": None,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        artifact.replace(output / FILE)
        (directory / "manifest.json").replace(output / "manifest.json")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=Path("/tmp/avito-fulltrain/target-039-results"))
    cli.add_argument("--metadata", type=Path, required=True)
    cli.add_argument("--template", type=Path, default=RAW / "test/sample_submission.parquet")
    cli.add_argument("--output", type=Path, default=ROOT / "solution/target-039-depth/long-feeds")
    args = cli.parse_args()
    result = export(args.archive, args.template, args.output, evaluate(args.archive, args.metadata))
    print(json.dumps({key: value for key, value in result.items() if key != "validation"}))
