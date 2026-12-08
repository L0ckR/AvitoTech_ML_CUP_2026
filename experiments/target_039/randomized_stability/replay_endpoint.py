"""Independently check fixed epochs and compare overlays in the published SID category slots."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "late_interaction"))
from replay_policies import (
    GATE_RECEIPT, GATE_VAL, KEYS, MAIN, RAW, ROOT, Reference, checked_scores,
    checked_validation, digest, fixed_baselines, gate_mask, holm, metrics_for,
    ordinal_prediction, overlay, raw_validation, read_categories, record, write_submission,
)

PARENTS = ("broad", "conditional")
MODES = ("full", "head")
BRANCHES = tuple(f"{parent}-{mode}" for parent in PARENTS for mode in MODES)


def checked_endpoints(archive, remote, validation_only):
    result = {}
    for name in BRANCHES:
        folder = archive / "runs" / name
        run = json.loads((folder / "run.json").read_text())
        parent, mode = name.split("-")
        if (run["state"], run["parent"], run["mode"]) != ("completed", parent, mode):
            raise ValueError(f"Unexpected branch metadata: {name}")
        final = remote["raw_test_final_endpoints"][name]
        paths = {split: folder / f"{split}-epoch-2.parquet" for split in ("validation", "test")}
        if archive / final["file"] != paths["test"] or final["sha256"] != run["score_files"][paths["test"].name]:
            raise ValueError(f"Wrong test endpoint in the Kaggle report: {name}")
        required = (paths["validation"],) if validation_only else paths.values()
        for path in required:
            if digest(path) != run["score_files"][path.name]:
                raise ValueError(f"Unexpected hash: {path}")
        result[name] = paths
    return result


def replay(archive, metadata, output, *, validation_only=False):
    report_path = archive / "comparison/report.json"
    remote = json.loads(report_path.read_text())
    if remote["state"] != "completed":
        raise ValueError("Expected the completed stability pilot")
    paths = checked_endpoints(archive, remote, validation_only)
    keys, per = raw_validation(metadata)
    reference = Reference(MAIN, metadata, keys, validation=True)
    sid = fixed_baselines(reference)["sid"]
    base = metrics_for(per, keys, sid)
    gate = gate_mask(keys)["sid"].to_numpy()
    archived = pl.read_parquet(GATE_VAL).with_columns(pl.col("feed_id").cast(pl.Int64)).sort("feed_id")
    remote_per = pl.read_parquet(archive / "comparison/per_feed.parquet").sort("feed_id")
    if not per["feed_id"].equals(archived["feed_id"]) or not per.select("feed_id", "tuning").equals(remote_per.select("feed_id", "tuning")):
        raise ValueError("Validation metadata changed across the archived predictions")
    np.testing.assert_allclose(base, np.where(gate, archived["deployment_behavioral"], archived["r02"]), rtol=0, atol=1e-12)
    test_keys = None
    test_template = RAW / "test/sample_submission.parquet"
    if not validation_only:
        test_keys = pl.read_parquet(test_template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
        if len(test_keys) != 2_904_806 or test_keys["feed_id"].n_unique() != 28_595:
            raise ValueError("Test template dimensions changed")

    per = per.with_columns(pl.Series("sid", base))
    for name, pair in paths.items():
        score = checked_validation(pair["validation"], keys)["score"].to_numpy()
        if test_keys is not None:
            checked_scores(pair["test"], test_keys)
        parent, mode = name.split("-")
        for view, ranks in zip(("single", "full_blend25", "slot_blend25"), reference.single_and_pooled(score)):
            np.testing.assert_allclose(metrics_for(per, keys, ranks), remote_per[f"{parent}_{mode}_2_{view}"], rtol=0, atol=1e-12)
        ordinal = ordinal_prediction(pair["validation"], keys, True)
        proposed = overlay(reference.feed, reference.item, reference.category, sid, ordinal)
        per = per.with_columns(pl.Series(name, metrics_for(per, keys, proposed)))

    effects = {
        name: {split: record(per.filter(pl.col("tuning") == flag), "sid", name)
               for split, flag in (("tuning", True), ("late", False))}
        for name in BRANCHES
    }
    adjusted = holm([max(x["p_signflip_two_sided"] for x in pair.values()) for pair in effects.values()])
    summary = {
        "comparison_sha256": digest(report_path),
        "validation_rows_verified_per_branch": len(keys),
        "test_rows_verified_per_branch": len(test_keys) if test_keys is not None else None,
        "policy": "fixed epoch 2, 25% ordinal overlay within the published SID category slots",
        "scope": "secondary comparison on previously used randomized validation time slices",
        "vs_sid": effects,
        "holm_over_max_tuning_late_p": dict(zip(BRANCHES, adjusted.tolist())),
    }
    output.mkdir(parents=True, exist_ok=True)
    per.write_parquet(output / "per_feed.parquet", compression="zstd")
    (output / "replay.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return paths, test_keys, test_template


def export(paths, keys, template, output, branch):
    receipt = json.loads(GATE_RECEIPT.read_text())
    baseline = ROOT / receipt["local_artifact"]
    if digest(baseline) != receipt["local_sha256"]:
        raise ValueError("The published SID file hash changed")
    feed, item = (keys[key].to_numpy() for key in KEYS)
    category = read_categories(RAW / "test/impressions", keys, validation=False)
    incumbent = checked_scores(baseline, keys)["score"].to_numpy()
    proposed = ordinal_prediction(paths[branch]["test"], keys, False)
    ranks = overlay(feed, item, category, incumbent, proposed)
    path = output / f"submission-stability-{branch}-sid.parquet"
    write_submission(keys.with_columns(pl.Series("score", ranks)), template, path)
    np.testing.assert_array_equal(checked_scores(path, keys)["score"], ranks)
    print(json.dumps({"file": str(path), "sha256": digest(path), "rows": len(ranks)}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--metadata", type=Path, default=Path("/tmp/avito-model-plan/real_val/impressions"))
    cli.add_argument("--validation-only", action="store_true", help="Replay the validation endpoints before downloading test scores")
    cli.add_argument("--export", choices=BRANCHES)
    args = cli.parse_args()
    if args.export and args.validation_only:
        cli.error("Test scores are required for export")
    sources, expected, template_file = replay(args.archive, args.metadata, args.output, validation_only=args.validation_only)
    if args.export:
        export(sources, expected, template_file, args.output, args.export)
