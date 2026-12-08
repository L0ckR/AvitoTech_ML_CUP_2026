"""Verify raw late-interaction scores and reconstruct the archived test policies."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from replicate_seeds import (
    ARMS, GATE_RECEIPT, KEYS, MAIN, RAW, RESULTS, ROOT, SEED666, SUBMISSION,
    Reference, checked_scores, digest, load_json,
)


def verify(archives):
    template = RAW / "test/sample_submission.parquet"
    keys = pl.read_parquet(template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    reference = Reference(MAIN, RAW / "test/impressions", keys, validation=False)
    _, sizes = np.unique(reference.feed, return_counts=True)
    active = (sizes >= 51) & (sizes <= 119)
    if (len(keys), len(sizes), int(active.sum())) != (2_904_806, 28_595, 7_704):
        raise ValueError("Unexpected template or incumbent coverage")
    preserve = np.repeat(active, sizes)
    old = load_json(GATE_RECEIPT)
    incumbent = ROOT / old["local_artifact"]
    if digest(incumbent) != old["local_sha256"]:
        raise ValueError("The published SID file has changed")
    fixed = checked_scores(incumbent, keys)["score"].to_numpy()

    sources = {}
    for seed, archive in archives.items():
        report_path = archive / "comparison/report.json"
        report = load_json(report_path)
        if report["state"] != "completed":
            raise ValueError(f"Missing completed comparison for seed {seed}")
        arms = {}
        for arm in ARMS:
            worker = archive / "runs" / arm
            run = load_json(worker / "run.json")
            source = worker / SUBMISSION
            sha = digest(source)
            expected = report["arms"][arm]
            if (run["seed"], run["arm"], run["selected_epoch"], sha) != (seed, arm, expected["epoch"], expected["test_sha256"]):
                raise ValueError(f"The raw test scores changed for {seed}/{arm}")
            logits = checked_scores(source, keys)["score"].to_numpy()
            _, _, slots = reference.single_and_pooled(logits)
            policies = {}
            for name, wanted in (("slot", slots), ("keep-sid", np.where(preserve, fixed, slots))):
                receipt = report["test"][f"{name}_{arm}"]
                exported = archive / "comparison" / receipt["file"]
                if digest(exported) != receipt["sha256"]:
                    raise ValueError(f"The recorded export changed for {seed}/{arm}/{name}")
                actual = checked_scores(exported, keys)["score"].to_numpy()
                np.testing.assert_array_equal(actual, wanted)
                policies[name] = receipt["sha256"]
            arms[arm] = {"selected_epoch": expected["epoch"], "raw_test_sha256": sha, "verified_exports": policies}
        sources[seed] = {"source_report_sha256": digest(report_path), "arms": arms}
    return {"keys_verified_per_file": len(keys), "feeds": len(sizes), "incumbent_sid_feeds": int(active.sum()),
            "incumbent_sha256": old["local_sha256"], "results": sources}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed-666", type=Path, default=SEED666)
    cli.add_argument("--seed-42", type=Path, default=RESULTS / "late-interaction-seed42-039")
    args = cli.parse_args()
    result = verify({666: args.seed_666, 42: args.seed_42})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
