"""Audit actual full-randomized inputs, three CPU steps and the archived test export."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from compare import KEYS, SEEDS, checked_scores, digest
from fit_refit import BATCH, BUDGET, label_hash, prepare_data, run_updates, tensor_hash
from neural_prepare import write_json
from refit_full import (
    CODE, FIXTURE, FULL, TEST_ROWS, export, input_labels, load_anchor,
    make_plan, raw_test_keys, test_keys, verify_fit_input,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mirror", "original", "test-impressions", "template", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    build_path = CODE / "build.json"
    build = json.loads(build_path.read_text())
    for name, expected in build["sources_sha256"].items():
        if digest(CODE / name) != expected:
            raise ValueError(f"Flat bundle hash differs for {name}")
    metadata, labels = input_labels(args.mirror / "val/impressions")
    if label_hash(labels) != build["fit_label_sha256"]:
        raise ValueError("Local randomized labels differ from the frozen official training labels")
    keys = test_keys(args.template)
    if not keys.equals(raw_test_keys(args.test_impressions)):
        raise ValueError("Local raw test impressions differ from the exact official template")
    prior = digest(args.mirror / "priors/item_priors.parquet")

    audits = {}
    previous = None
    for seed in SEEDS:
        state, model = load_anchor(args.original, seed, build)
        plan = make_plan(metadata, seed)
        feed_ids = metadata["feed_id"].to_numpy()[plan]
        multiplicity = np.unique(feed_ids, return_counts=True)[1]
        if (
            len(np.unique(feed_ids[:FULL])) != FULL or len(np.unique(feed_ids[FULL:])) != BUDGET - FULL
            or (multiplicity == 1).sum() != 2*FULL - BUDGET or (multiplicity == 2).sum() != BUDGET - FULL
        ):
            raise ValueError(f"Incorrect whole-pass and extra randomized visits for seed {seed}")
        if previous != state["normalization"]:
            data = prepare_data(args.mirror, state)
            verify_fit_input(data, metadata, labels)
            previous = state["normalization"]
        smoke = run_updates(model, data, plan[:BATCH], seed, "cpu")
        if (
            smoke["actual_steps"] != 1 or smoke["observed_feeds"] != BATCH
            or smoke["ordered_feed_sha256"] != tensor_hash(feed_ids[:BATCH])
        ):
            raise ValueError(f"No verified CPU optimizer update for seed {seed}")
        audits[str(seed)] = {
            "scheduled_unique": FULL, "scheduled_visits": len(plan), "scheduled_steps": len(plan)//BATCH,
            "scheduled_passes": [FULL, BUDGET - FULL], "full_order_sha256": tensor_hash(feed_ids),
            "cpu_update": smoke,
        }
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = export(args.output / "fixture", args.template, args.original, build, fixture=True)
    scores = checked_scores(args.output / "fixture" / FIXTURE, keys)
    sid = checked_scores(CODE / build["sid_file"], keys)
    r02 = checked_scores(args.original / "submission-ensemble.parquet", keys)
    mask = keys.with_columns(pl.len().over("feed_id").is_between(51, 119).alias("gate"))["gate"].to_numpy()
    oracle = np.where(mask, sid["score"].to_numpy(), r02["score"].to_numpy())
    np.testing.assert_array_equal(scores["score"].to_numpy().view(np.uint32), oracle.view(np.uint32))
    if scores.select(KEYS).height != TEST_ROWS:
        raise ValueError("Incomplete test fixture export")
    audit = {
        "state": "prepared_and_cpu_verified",
        "build_sha256": digest(build_path), "all_fit_labels_sha256": build["fit_label_sha256"],
        "unique_labeled_feeds": len(metadata), "labeled_rows": len(labels),
        "held_out_randomized_feeds": 0,
        "cpu_smoke_prior_sha256": prior, "cpu_smoke_prior_matches_production_bytes": prior == build["prior_sha256"],
        "seeds": audits, "export_fixture_matches_public_sid_and_original_r02_bit_exact": True,
        "export_fixture_archive_r02_ensemble_sha256": digest(args.original / "submission-ensemble.parquet"),
        "export_fixture": fixture,
    }
    write_json(args.output / "verification.json", audit)
    print(json.dumps({"state": audit["state"], "genuine_cpu_steps": len(audits),
                      "test_keys": fixture["test_keys"], "sid_preserved_scores": fixture["sid_preserved_scores_bit_exact"]}))


if __name__ == "__main__":
    main()
