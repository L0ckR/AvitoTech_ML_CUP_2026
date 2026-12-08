"""Verify a flat package on the actual data, with one FP32 update in every arm."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from assess_refit import official_suffix
from compare import digest
from fit_refit import (
    ARM_CUTOFFS, BATCH, BUDGET, CONTROL, EXPANDED, SEEDS,
    label_hash, load_anchor, make_plan, prepare_data, run_updates,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "prepared", "original", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    build = json.loads(args.build.read_text())
    meta, labels, held = official_suffix(args.prepared / "val/impressions")
    if label_hash(labels) != build["suffix_label_sha256"]:
        raise ValueError("The CPU mirror differs from the fixed official suffix")
    pairs = {}
    for seed in SEEDS:
        checkpoint = args.original / f"seed-{seed}/pretrained.pt"
        if digest(checkpoint) != build["anchors"][str(seed)]:
            raise ValueError("Original warm anchor hash changed")
        anchor, _ = load_anchor(checkpoint, seed)
        data = prepare_data(args.prepared, anchor)
        if not data.feeds.equals(meta):
            raise ValueError("Loader is not aligned to official feed metadata")
        controls = {}
        for arm in ARM_CUTOFFS:
            plan, passes, suffix = make_plan(data.feeds, arm, seed)
            idx = np.concatenate([np.arange(data.offsets[i], data.offsets[i+1]) for i in suffix])
            observed = data.keys[idx].with_columns(pl.Series("target", data.targets.numpy()[idx], dtype=pl.Int8))
            if label_hash(observed) != build["suffix_label_sha256"] or np.intersect1d(plan, suffix).size:
                raise ValueError("Suffix keys or labels overlap the planned fit")
            _, model = load_anchor(checkpoint, seed)
            smoke = run_updates(model, data, plan[:BATCH], seed, "cpu")
            expected_unique = CONTROL if arm == "control" else EXPANDED
            if len(np.unique(plan)) != expected_unique or len(plan) != BUDGET or smoke["actual_steps"] != 1:
                raise ValueError("Missing unique fit exposures or actual CPU optimizer step")
            controls[arm] = {
                "passes": passes, "scheduled_unique": expected_unique, "scheduled_occurrences": len(plan),
                "actual_fp32_smoke": smoke,
            }
        for key in ("checkpoint_before_sha256", "applied_dropout_seed_sha256"):
            if controls["control"]["actual_fp32_smoke"][key] != controls["expanded"]["actual_fp32_smoke"][key]:
                raise ValueError(f"Unmatched smoke test pairs: {key}")
        initial, _, _ = make_plan(data.feeds, "control", seed)
        expanded, _, _ = make_plan(data.feeds, "expanded", seed)
        allowed = data.feeds["timestamp"].to_numpy() <= ARM_CUTOFFS["control"]
        np.testing.assert_array_equal(initial[:CONTROL], expanded[:EXPANDED][allowed[expanded[:EXPANDED]]])
        pairs[str(seed)] = controls
    result = {
        "state": "verified", "flat_packaged_sources": True,
        "genuine_randomized_cpu_update_per_branch": True,
        "same_relative_first_pass_on_common_feeds": True,
        "suffix_feeds": len(held), "suffix_candidates": len(labels),
        "suffix_label_hash": label_hash(labels), "seed_pairs": pairs,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"state": "verified", "real_fp32_cpu_steps": len(pairs)*len(ARM_CUTOFFS),
                      "suffix": len(held), "suffix_labels": len(labels)}), flush=True)


if __name__ == "__main__":
    main()
