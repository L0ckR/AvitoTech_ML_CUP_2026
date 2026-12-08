"""Measure two independent late-interaction seeds and their equal-rank ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from replay_policies import (
    ARMS, GATE_RECEIPT, KEYS, MAIN, RAW, RESULTS, ROOT, SUBMISSION, VALIDATION,
    Reference, checked_scores, digest, fixed_baselines, load_json, metrics_for,
    ordinal, ordinal_prediction, raw_validation, read_categories, record,
    write_submission,
)
from objective import fixed_category_slots

SEED666 = RESULTS / "late-interaction-resume-039"


def checked_arm(archive, seed, arm, keys, validation):
    report = load_json(archive / "comparison/report.json")
    chosen = report["arms"][arm]
    folder = archive / "runs" / arm
    run = load_json(folder / "run.json")
    if report["state"] != "completed" or run["state"] != "completed" or run["seed"] != seed or run["arm"] != arm:
        raise ValueError(f"Unexpected {seed} checkpoint for {arm}")
    name = VALIDATION if validation else SUBMISSION
    checksum = "validation_sha256" if validation else "test_sha256"
    path = folder / name
    if digest(path) != chosen[checksum]:
        raise ValueError(f"Raw score hash changed for {seed}/{arm}")
    return ordinal_prediction(path, keys, validation), {"epoch": chosen["epoch"], "sha256": chosen[checksum]}


def replay(archives, metadata, output):
    keys, per = raw_validation(metadata)
    reference = Reference(MAIN, metadata, keys, validation=True)
    originals = fixed_baselines(reference)
    base = originals["sid"]
    values = {name: metrics_for(per, keys, rank) for name, rank in originals.items()}
    values["r02"] = metrics_for(per, keys, reference.base)
    sources = {}
    for arm in ARMS:
        rank = []
        for seed, archive in archives.items():
            single, source = checked_arm(archive, seed, arm, keys, True)
            values[f"{arm}_{seed}"] = metrics_for(per, keys, single)
            sources[f"{arm}_{seed}"] = source
            rank.append(single)
        pair = ordinal(reference.feed, reference.item, rank[0] + rank[1])
        blend = base + pair
        slots = fixed_category_slots(reference.feed, reference.item, reference.category, base, blend)
        values[f"{arm}_pair"] = metrics_for(per, keys, pair)
        values[f"{arm}_half"] = metrics_for(per, keys, ordinal(reference.feed, reference.item, blend))
        values[f"{arm}_slots"] = metrics_for(per, keys, slots)
    per = per.with_columns(*(pl.Series(name, ndcg) for name, ndcg in values.items()))
    pairs = [(f"conditional_{suffix}", f"broad_{suffix}") for suffix in (666, 42, "pair", "half", "slots")]
    pairs += [(f"{arm}_{suffix}", base) for arm in ARMS for suffix in ("pair", "half", "slots") for base in ("sid", "long")]
    report = {}
    for split, flag in (("tuning", True), ("late", False)):
        rows = per.filter(pl.col("tuning") == flag)
        report[split] = {f"{a}_vs_{b}": record(rows, b, a) for a, b in pairs}
    result = {"evaluation": report, "source_hashes": sources}
    output.mkdir(parents=True, exist_ok=True)
    per.write_parquet(output / "per_feed.parquet", compression="zstd")
    (output / "replication.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def export(archives, output, arm, method):
    template = RAW / "test/sample_submission.parquet"
    keys = pl.read_parquet(template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if len(keys) != 2_904_806 or keys["feed_id"].n_unique() != 28_595:
        raise ValueError("Test size does not match the official template")
    feed, item = (keys[key].to_numpy() for key in KEYS)
    members = [checked_arm(p, seed, arm, keys, False)[0] for seed, p in archives.items()]
    pair = ordinal(feed, item, members[0] + members[1])
    if method == "pair":
        score = pair
    else:
        baseline = load_json(GATE_RECEIPT)
        old_file = ROOT / baseline["local_artifact"]
        if digest(old_file) != baseline["local_sha256"]:
            raise ValueError("The Public reference checksum changed")
        base = checked_scores(old_file, keys)["score"].to_numpy()
        if method == "half":
            score = ordinal(feed, item, base + pair)
        else:
            category = read_categories(RAW / "test/impressions", keys, validation=False)
            score = fixed_category_slots(feed, item, category, base, base + pair)
    path = output / f"submission-interaction-replication-{arm}-{method}.parquet"
    write_submission(keys.with_columns(pl.Series("score", score)), template, path)
    np.testing.assert_array_equal(checked_scores(path, keys)["score"], score)
    return path, digest(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed-666", type=Path, default=SEED666)
    cli.add_argument("--seed-42", type=Path, required=True)
    cli.add_argument("--metadata", type=Path, default=Path("/tmp/avito-model-plan/real_val/impressions"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--export", nargs=2, metavar=("ARM", "METHOD"))
    args = cli.parse_args()
    if args.export is not None and (args.export[0] not in ARMS or args.export[1] not in ("pair", "half", "slots")):
        cli.error("Choose an arm (broad or conditional) and policy (pair, half or slots)")
    archives = {666: args.seed_666, 42: args.seed_42}
    replay(archives, args.metadata, args.output)
    if args.export is not None:
        path, sha = export(archives, args.output, *args.export)
        print(json.dumps({"path": str(path), "sha256": sha}))
