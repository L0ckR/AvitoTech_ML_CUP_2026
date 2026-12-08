"""Compare joint conditional item utilities with independently fitted production priors."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.target_039.retrieval.measure import (
    FIT_END,
    R02,
    TUNE_END,
    VAL,
    fit_logit,
    load_scores,
    ordinal,
    paired_statistics,
    per_feed_ndcg,
)

CUT = int(datetime(2026, 9, 17, tzinfo=timezone.utc).timestamp())
FIELDS = ["item_id", "pos", "target", "category_id", "f1", "f4", "f5"]
KEYS = ["feed_id", "item_id"]
NUM_CELLS = 64 * 7 * 2 * 27
CALIBRATION_PARTS = 8
RIDGE = 3.0
ITERATIONS = 14


def offset_cells(rows):
    exploded = rows.with_columns(pl.col("pos").list.max().alias("max_pos")).explode(FIELDS)
    item, pos, target, category, f1, f4, f5, max_pos = (
        exploded[name].to_numpy() for name in (*FIELDS, "max_pos")
    )
    if category.min() < 0 or category.max() >= 64:
        raise ValueError("Expected released category dictionary")
    position_bin = np.digitize(pos, [1, 5, 15, 30, 80, 150])
    terminal = (np.where(max_pos < 30, max_pos - 2, max_pos) == pos).astype(np.int32)
    a, b, c = (np.digitize(np.nan_to_num(value, nan=0.5), [0.33, 0.66])
               for value in (f1, f4, f5))
    group = ((category.astype(np.int32) * 7 + position_bin) * 2 + terminal) * 27
    sizes = rows["item_id"].list.len().to_numpy().astype(np.int32)
    return group + 9 * a + 3 * b + c, item, target, sizes


def starts(sizes):
    return np.r_[0, np.cumsum(sizes, dtype=np.int64)[:-1]]


def normalize_by_feed(values, sizes):
    return values / np.repeat(np.add.reduceat(values, starts(sizes)), sizes)


def build(paths):
    count = np.zeros(NUM_CELLS)
    positive_mass = np.zeros(NUM_CELLS)
    rng = np.random.default_rng(97436)
    order = rng.permutation(len(paths))
    calibration = set(order[:CALIBRATION_PARTS].tolist())
    select = ["timestamp", *FIELDS]
    for index in sorted(calibration):
        frame = pl.read_parquet(paths[index], columns=select).filter(pl.col("timestamp") < CUT)
        code, _, target, sizes = offset_cells(frame)
        count += np.bincount(code, minlength=NUM_CELLS)
        label_weight = normalize_by_feed(target.astype(np.float32), sizes)
        positive_mass += np.bincount(code, weights=label_weight, minlength=NUM_CELLS)

    offset = ((positive_mass + 0.20) / (count + 20)).astype(np.float32)
    storage = {"fit": [], "later": []}
    times = {"fit": [], "later": []}
    splits = [("fit", pl.col("timestamp") < CUT), ("later", pl.col("timestamp") >= CUT)]
    for index, path in enumerate(paths):
        frame = pl.read_parquet(path, columns=select)
        for split, expression in splits:
            if split == "fit" and index in calibration:
                continue
            part = frame.filter(expression)
            if part.is_empty():
                continue
            code, item, target, sizes = offset_cells(part)
            probability = normalize_by_feed(offset[code], sizes)
            storage[split].append((item, probability, target, sizes))
            times[split].append((part["timestamp"].min(), part["timestamp"].max()))
        if (index + 1) % 16 == 0 or index + 1 == len(paths):
            print(json.dumps({"shards": index + 1}), flush=True)

    packets = {
        split: tuple(np.concatenate(column) for column in zip(*shards, strict=True))
        for split, shards in storage.items()
    }
    ranges = {
        split: {"earliest": min(first for first, _ in windows),
                "latest": max(last for _, last in windows)}
        for split, windows in times.items()
    }
    return packets, ranges


def fit_effects(sample):
    item, p0, target, sizes = sample
    ids, index = np.unique(item, return_inverse=True)
    index = index.astype(np.int32)
    observation = normalize_by_feed(target.astype(np.float32), sizes)
    labelled = np.bincount(index, weights=observation, minlength=len(ids)).astype(np.float32)
    expected = np.bincount(index, weights=p0, minlength=len(ids)).astype(np.float32)
    seen = np.bincount(index, minlength=len(ids)).astype(np.int32)
    no_id = ids <= 0
    independent = np.zeros(len(ids), np.float32)
    for _ in range(ITERATIONS):
        posterior = expected * np.exp(independent)
        gradient = posterior - labelled + RIDGE * independent
        gradient[no_id] = 0
        independent -= gradient / (posterior + RIDGE)

    conditional = independent.copy()
    trace = []
    for iteration in range(ITERATIONS):
        probability = normalize_by_feed(p0 * np.exp(conditional[index]), sizes)
        posterior = np.bincount(index, weights=probability, minlength=len(ids)).astype(np.float32)
        gradient = posterior - labelled + RIDGE * conditional
        gradient[no_id] = 0
        if iteration in (0, 3, 7, ITERATIONS - 1):
            trace.append(float(np.max(np.abs(gradient))))
            print(json.dumps({"iteration": iteration, "max_gradient": trace[-1]}), flush=True)
        conditional -= 0.8 * gradient / (posterior + RIDGE)
    return ids, seen, independent, conditional, trace


def apply_effect(item, ids, effect):
    idx = np.searchsorted(ids, item)
    available = (item > 0) & (idx < len(ids))
    available[available] = ids[idx[available]] == item[available]
    values = np.zeros(len(item), dtype=effect.dtype)
    values[available] = effect[idx[available]]
    return values


def held_production(sample, ids, seen, independent, conditional):
    item, p0, target, sizes = sample
    positive = normalize_by_feed(target.astype(np.float32), sizes)
    versions = {"offset": p0}
    for name, values in (("poisson", independent), ("conditional", conditional)):
        versions[name] = normalize_by_feed(p0 * np.exp(apply_effect(item, ids, values)), sizes)
    start = starts(sizes)
    losses = {
        name: -np.add.reduceat(positive * np.log(np.maximum(values, 1e-12)), start)
        for name, values in versions.items()
    }
    delta = losses["conditional"] - losses["poisson"]
    return {
        "feeds": len(sizes),
        "rows": len(item),
        "predictive_listnet": {name: float(values.mean()) for name, values in losses.items()},
        "conditional_minus_count": float(delta.mean()),
        "standard_error_iid_feeds": float(delta.std(ddof=1) / np.sqrt(len(delta))),
        "covered_rows_min2": int((apply_effect(item, ids, seen) >= 2).sum()),
    }


def randomized(ids, seen, independent, conditional, production_latest):
    val = (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
        .select(*KEYS, "user_id", "timestamp", "target")
        .explode("item_id", "target")
        .sort(KEYS)
        .collect()
    )
    feed, item, user, timestamp, target = (
        val[name].to_numpy() for name in (*KEYS, "user_id", "timestamp", "target")
    )
    if production_latest >= timestamp.min():
        raise ValueError("Production and randomized timelines overlap")
    fit = timestamp <= FIT_END
    old = load_scores(val.filter(pl.Series(fit)), True)
    hold = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    scored_columns = [*KEYS, "target"]
    if not hold.select(scored_columns).equals(val.filter(pl.Series(~fit)).select(scored_columns)):
        raise ValueError("Held-out labels or keys do not match r02")

    seed_ranks = np.column_stack([ordinal(feed[fit], item[fit], values) for values in old.T])
    _, fit_sizes = np.unique(feed[fit], return_counts=True)
    _, held_starts, held_sizes = np.unique(feed[~fit], return_counts=True, return_index=True)
    r02_score = hold["score"].to_numpy()
    percentile = np.empty(len(feed), dtype=np.float32)
    percentile[fit] = 4 * seed_ranks.mean(1) / np.repeat(fit_sizes, fit_sizes)
    percentile[~fit] = 4 * r02_score / np.repeat(held_sizes, held_sizes)

    exposure = apply_effect(item, ids, seen)
    present = exposure >= 2
    log_exposure = np.log1p(exposure) * present
    a, b = (apply_effect(item, ids, values) for values in (independent, conditional))
    ranks = {"r02": r02_score}
    for name, effect in (("count", a), ("joint", b)):
        x = np.column_stack((percentile, present, log_exposure, np.where(present, effect, 0)))
        x = x.astype(np.float32)
        x /= x[fit].std(0).clip(0.05)
        weight = fit_logit(x[fit], starts(fit_sizes), fit_sizes, target[fit])
        if weight[0] <= 0:
            raise ValueError("Expected a positive baseline coefficient")
        ranks[name] = ordinal(feed[~fit], item[~fit], x[~fit] @ weight)

    oracle = percentile[~fit] + 8 * np.where(present[~fit], 2 * target[~fit] - 1, 0)
    ranks["oracle"] = ordinal(feed[~fit], item[~fit], oracle)
    grades = {
        name: per_feed_ndcg(feed[~fit], target[~fit], score)[1]
        for name, score in ranks.items()
    }
    early = timestamp[~fit][held_starts] <= TUNE_END
    held_feed = feed[~fit][held_starts].astype(np.int64)
    held_user = user[~fit][held_starts]
    clusters = np.where(held_user > 0, held_user, -held_feed - 1)

    output = {}
    for split, mask in (("early", early), ("late", ~early)):
        rows = np.repeat(mask, held_sizes)
        covered = rows & present[~fit]
        control = a[~fit][covered]
        treatment = b[~fit][covered]
        output[split] = {
            "feeds": int(mask.sum()),
            "rows": int(rows.sum()),
            "coverage_rows": int(covered.sum()),
            "positives_covered": int(target[~fit][covered].sum()),
            "effect_correlation": float(np.corrcoef(control, treatment)[0, 1]),
            "independent_effect_std": float(np.std(control)),
            "difference_std": float(np.std(control - treatment)),
            "ndcg": {name: float(values[mask].mean()) for name, values in grades.items()},
            "pairs": {
                f"{i}_vs_{j}": paired_statistics((grades[i] - grades[j])[mask], clusters[mask])
                for i, j in (("joint", "count"), ("joint", "r02"), ("count", "r02"))
            },
            "oracle_restricted_gain": float((grades["oracle"] - grades["r02"])[mask].mean()),
            "oracle_joint_over_count": float(np.maximum(grades["joint"] - grades["count"], 0)[mask].mean()),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Verified local production inventory")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON file")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    names = sorted(manifest)
    paths = [Path(manifest[name]["path"]) for name in names]
    if len(paths) != 62 or len({path.resolve() for path in paths}) != len(paths):
        parser.error("Expected the original 62 distinct production shard paths")
    if any(not path.is_file() for path in paths):
        parser.error("Manifest references a missing local production shard")

    packets, ranges = build(paths)
    ids, seen, count, utility, trace = fit_effects(packets["fit"])
    result = {
        "parts": len(paths),
        "offset_calibration_parts": CALIBRATION_PARTS,
        "treatment_fit_feeds": len(packets["fit"][3]),
        "treatment_fit_rows": len(packets["fit"][0]),
        "distinct_production_item_ids": int((ids > 0).sum()),
        "fit_gradient_trace": trace,
        "ranges": ranges,
    }
    if ranges["fit"]["latest"] >= ranges["later"]["earliest"]:
        raise ValueError("Production fit and held-out timelines overlap")
    result["production"] = held_production(packets["later"], ids, seen, count, utility)
    print(json.dumps(result["production"]), flush=True)
    del packets
    result["randomized"] = randomized(ids, seen, count, utility, ranges["later"]["latest"])
    result["production_inventory_crc32"] = {name: manifest[name]["crc32"] for name in names}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
