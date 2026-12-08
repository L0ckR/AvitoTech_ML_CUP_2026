"""Replay the late-interaction pilot and test slots of the actual incumbents."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay_pair import (
    GATE_RECEIPT, GATE_VAL, KEYS, MAIN, RAW, ROOT, SEEDS, SUBMISSION, VALIDATION,
    checked_scores, checked_validation, digest, gate_mask, holm, metrics_for,
    raw_validation, record, write_submission,
)
from assess_interaction import ARMS, Reference, read_categories
from compare import ordinal
from objective import fixed_category_slots

RESULTS = Path("/tmp/avito-fulltrain/target-039-results")
SID_RUNS = Path("/tmp/avito-fulltrain/sid-next-results/sid-next/runs/behavioral")
SID = ROOT / "solution/sid-next-item-20261118"
LONG = ROOT / "solution/target-039-depth/long-feeds"
DEPTH = RESULTS / "depth-039/runs/depth2"
BASES = ("sid", "long")


def load_json(path):
    return json.loads(path.read_text())


def ordinal_prediction(path, expected, validation):
    frame = checked_validation(path, expected) if validation else checked_scores(path, expected)
    return ordinal(frame["feed_id"].to_numpy(), frame["item_id"].to_numpy(), frame["score"].to_numpy())


def fixed_baselines(reference):
    expected, feed, item = reference.keys, reference.feed, reference.item
    lengths = gate_mask(expected)["len"].to_numpy()
    sid_report = load_json(SID / "report.json")
    sid_rank = 2 * reference.summed.astype(np.float64)
    for seed in SEEDS[:2]:
        path = SID_RUNS / f"seed-{seed}" / VALIDATION
        if digest(path) != sid_report["inputs"][f"behavioral_{seed}"]["sha256"][VALIDATION]:
            raise ValueError("Source SID predictions changed")
        sid_rank += ordinal_prediction(path, expected, True)
    sid = np.where(np.repeat((lengths >= 51) & (lengths <= 119), lengths), ordinal(feed, item, sid_rank), reference.base)
    depth_report = load_json(RESULTS / "depth-039/comparison/report.json")
    path = DEPTH / VALIDATION
    if digest(path) != depth_report["predictions"]["depth2"]["hashes"][VALIDATION]:
        raise ValueError("Source two-layer predictions changed")
    depth = ordinal(feed, item, reference.summed + ordinal_prediction(path, expected, True))
    long = np.where(np.repeat(lengths >= 120, lengths), depth, sid)
    return {"sid": sid, "long": long}


def overlay(feed, item, categories, baseline, added):
    score = 3 * baseline + added
    slotted = fixed_category_slots(feed, item, categories, baseline, score)
    before = np.lexsort((item, -baseline, feed))
    after = np.lexsort((item, -slotted, feed))
    if not np.array_equal(categories[before], categories[after]):
        raise ValueError("The policy changed the original category order")
    return slotted


def replay(args):
    report = load_json(args.archive / "comparison/report.json")
    if report["state"] != "completed":
        raise ValueError("Expected the completed interaction pilot")
    expected, per = raw_validation(args.metadata)
    reference = Reference(MAIN, args.metadata, expected, validation=True)
    base = fixed_baselines(reference)
    measure = {name: metrics_for(per, expected, score) for name, score in base.items()}
    old = pl.read_parquet(GATE_VAL).with_columns(pl.col("feed_id").cast(pl.Int64)).sort("feed_id")
    if not old["feed_id"].equals(per["feed_id"]):
        raise ValueError("SID policy feed metadata changed")
    gate = gate_mask(expected)["sid"].to_numpy()
    np.testing.assert_allclose(measure["sid"], np.where(gate, old["deployment_behavioral"], old["r02"]), rtol=0, atol=1e-12)
    prior = load_json(LONG / "verification.json")["metrics"]
    for name, flag in (("tuning", True), ("late", False)):
        mask = per["tuning"].to_numpy() == flag
        np.testing.assert_allclose(measure["long"][mask].mean(), prior[name]["candidate_ndcg"], rtol=0, atol=1e-12)

    remote = pl.read_parquet(args.archive / "comparison/per_feed.parquet").sort("feed_id")
    if not remote.select("feed_id", "tuning").equals(per.select("feed_id", "tuning")):
        raise ValueError("Pilot feed key and chronological metadata changed")
    for arm in ARMS:
        path = args.archive / "runs" / arm / VALIDATION
        if digest(path) != report["arms"][arm]["validation_sha256"]:
            raise ValueError(f"Validation hash differs for {arm}")
        frame = checked_validation(path, expected)
        for kind, rank in zip(("single", "full", "slot"), reference.single_and_pooled(frame["score"].to_numpy())):
            np.testing.assert_allclose(metrics_for(per, expected, rank), remote[f"{kind}_{arm}"], rtol=0, atol=1e-12)
        added = ordinal(reference.feed, reference.item, frame["score"].to_numpy())
        for name, ranks in base.items():
            proposed = overlay(reference.feed, reference.item, reference.category, ranks, added)
            measure[f"{name}_{arm}"] = metrics_for(per, expected, proposed)
    per = per.with_columns(*(pl.Series(name, value) for name, value in measure.items()))
    estimates = {}
    for name in BASES:
        for arm in ARMS:
            estimates[f"{name}_{arm}"] = {split: record(per.filter(pl.col("tuning") == tuning), name, f"{name}_{arm}") for split, tuning in (("tuning", True), ("late", False))}
    adjusted = holm([max(result["p_signflip_two_sided"] for result in group.values()) for group in estimates.values()])
    result = {"comparison_sha256": digest(args.archive / "comparison/report.json"), "rank_replay": "single, unrestricted, and original category-slot validation predictions agree per feed", "estimates": estimates, "holm": dict(zip(estimates, adjusted.tolist()))}
    if args.export is not None:
        result["export"] = export(args, report)
    per.write_parquet(args.output / "per_feed.parquet", compression="zstd")
    (args.output / "replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def export(args, report):
    name, arm = args.export
    template = RAW / "test/sample_submission.parquet"
    expected = pl.read_parquet(template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if len(expected) != 2_904_806 or expected["feed_id"].n_unique() != 28_595:
        raise ValueError("Expected every official test template key")
    manifest = load_json(LONG / "manifest.json") if name == "long" else load_json(GATE_RECEIPT)
    found = LONG / manifest["candidate"] if name == "long" else ROOT / manifest["local_artifact"]
    sha = manifest["sha256"] if name == "long" else manifest["local_sha256"]
    path = args.archive / "runs" / arm / SUBMISSION
    if digest(found) != sha or digest(path) != report["arms"][arm]["test_sha256"]:
        raise ValueError("Source test score hash mismatch")
    feed, item = (expected[key].to_numpy() for key in KEYS)
    category = read_categories(RAW / "test/impressions", expected, validation=False)
    baseline = checked_scores(found, expected)["score"].to_numpy()
    ranks = overlay(feed, item, category, baseline, ordinal_prediction(path, expected, False))
    target = args.output / f"submission-{name}-interaction-{arm}.parquet"
    write_submission(expected.with_columns(pl.Series("score", ranks)), template, target)
    np.testing.assert_array_equal(checked_scores(target, expected)["score"], ranks)
    return {"file": target.name, "sha256": digest(target), "rows": len(ranks), "public_ndcg": None}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=RESULTS / "late-interaction-039")
    cli.add_argument("--metadata", type=Path, default=Path("/tmp/avito-model-plan/real_val/impressions"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--export", nargs=2, metavar=("BASE", "ARM"))
    args = cli.parse_args()
    if args.export is not None and (args.export[0] not in BASES or args.export[1] not in ARMS):
        cli.error(f"Choose a baseline from {BASES} and an arm from {ARMS}")
    args.output.mkdir(parents=True, exist_ok=True)
    replay(args)
