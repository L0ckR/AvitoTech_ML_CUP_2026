"""Measure within-item vector drift and test its signed relation to user context."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
from measure import FIT_END, R02, TRAIN, TUNE_END, VAL, fit_logit, load_scores, load_vectors, ordinal, paired_statistics, per_feed_ndcg
from quantize import unit

KEYS = ["feed_id", "item_id"]
ITEM = "item_id"
IDX = "item_id__embedding_idx"
HIST = ["history__item_id", "history__item_id__embedding_idx"]
HIST_LENGTH = 32
DRIFT_MIN = 1e-5
ANGLE_BINS = [0.03, 0.10, 0.20, 0.45, 0.80]


def prepare():
    old_parts = sorted((TRAIN / "impressions").glob("*.parquet"))
    recent_feeds = (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
        .select(
            "feed_id", "timestamp", "user_id", "user_embedding",
            *(pl.col(c).list.head(HIST_LENGTH) for c in HIST),
            "item_id", "category_id", IDX, "target",
        )
        .sort("feed_id")
        .collect()
    )
    if len(old_parts) != 16:
        raise ValueError("Expected the 16 local official production shards")
    current = recent_feeds.drop(*HIST, "user_embedding").explode(ITEM, "category_id", IDX, "target")
    source = (
        pl.scan_parquet(old_parts)
        .select("feed_id", "timestamp", ITEM, "category_id", IDX)
        .explode(ITEM, "category_id", IDX)
        .join(current.select(ITEM).unique().lazy(), on=ITEM, how="semi")
        .filter(pl.col(ITEM) > 0)
        .collect()
    )
    if source["timestamp"].max() >= current["timestamp"].min():
        raise ValueError("Production vector selection must precede every randomized feed")
    latest = source.group_by(ITEM).agg(
        pl.len().alias("old_views"),
        pl.struct(IDX, "category_id", "timestamp")
        .sort_by(pl.col(IDX) >= 0, "timestamp", "feed_id", IDX)
        .last()
        .alias("prior"),
    ).unnest("prior").rename({IDX: "old_index", "category_id": "old_category", "timestamp": "old_time"})
    recent = current.join(latest, on=ITEM, how="left", validate="m:1").sort(KEYS)
    feeds = recent_feeds.select("feed_id", "user_embedding", *HIST)
    return source, recent, feeds


def split_versions(rows, vectors):
    pairs = rows.filter((pl.col(ITEM) > 0) & (pl.col(IDX) >= 0)).select(ITEM, IDX)
    variants = pairs.group_by(ITEM).agg(pl.len().alias("views"), pl.col(IDX).n_unique().alias("versions"))
    different_index = variants.filter(pl.col("versions") > 1).select(ITEM)
    suspect = pairs.join(different_index, on=ITEM, how="semi").unique().sort(ITEM, IDX)
    if suspect.height:
        raw = np.ascontiguousarray(vectors[suspect[IDX].to_numpy()])
        change = np.any(raw[1:] != raw[:-1], axis=1)
        keys = suspect[ITEM].to_numpy()
        truly_different = int(np.unique(keys[1:][change & (keys[1:] == keys[:-1])]).size)
    else:
        truly_different = 0
    return {
        "ids_with_two_indexed_appearances": int((variants["views"] >= 2).sum()),
        "ids_with_two_or_more_indices": different_index.height,
        "ids_with_two_or_more_byte_distinct_vectors": truly_different,
    }


def get_drift(rows, past, current):
    old = rows["old_index"].fill_null(-1).to_numpy()
    new = rows[IDX].to_numpy()
    indexed = (old >= 0) & (new >= 0)
    choose = np.flatnonzero(indexed)
    raw_old, raw_now = past[old[choose]], current[new[choose]]
    observed = np.any(raw_old != 0, axis=1) & np.any(raw_now != 0, axis=1)
    covered = np.zeros(rows.height, dtype=bool)
    covered[choose[observed]] = True
    changed = np.zeros_like(covered)
    changed[choose[observed]] = np.any(raw_old[observed] != raw_now[observed], axis=1)
    choose = np.flatnonzero(changed)
    new_unit, old_unit = unit(current[new[choose]]), unit(past[old[choose]])
    delta = new_unit - old_unit
    length = np.linalg.norm(delta, axis=1)
    strength = np.zeros(rows.height, dtype=np.float32)
    strength[choose] = length
    same_cat = (
        rows["category_id"].to_numpy() == rows["old_category"].fill_null(-1).to_numpy()
    )
    return {
        "present_prior_id": rows["old_views"].is_not_null().to_numpy(),
        "two_valid_indices": indexed,
        "two_nonzero_vectors": covered,
        "bytes_changed": changed,
        "vector_direction_l2": strength,
        "same_category": same_cat,
    }, choose, delta, new_unit


def check_r02_rows(recent):
    held = recent.filter(pl.col("timestamp") > FIT_END)
    baseline = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not baseline.select(*KEYS, "target").equals(held.select(*KEYS, "target")):
        raise ValueError("Baseline keys or labels differ")
    return baseline["score"].to_numpy()


def oracle(rows, baseline, coverage):
    feed, key, y = (rows[k].to_numpy() for k in (*KEYS, "target"))
    rank = ordinal(feed, key, baseline)
    cap = float(rank.max()) + 1
    rerank = rank + cap * np.where(coverage, 2 * y - 1, 0)
    orig = per_feed_ndcg(feed, y, rank)[1]
    upper = per_feed_ndcg(feed, y, ordinal(feed, key, rerank))[1]
    return float((upper - orig).mean())


def inventory(rows, drift, baseline):
    ts = rows["timestamp"].to_numpy()
    cut = {
        "early": (ts > FIT_END) & (ts <= TUNE_END),
        "late": ts > TUNE_END,
    }
    y, feed = (rows[c].to_numpy() for c in ("target", "feed_id"))
    angle = drift["vector_direction_l2"]
    flags = {key: values for key, values in drift.items() if key not in ("vector_direction_l2", "same_category")}
    flags.update({"same_category_with_vectors": drift["same_category"] & drift["two_nonzero_vectors"], "angular_nonzero": angle > DRIFT_MIN, "angular_ge_0.10": angle >= 0.10, "angular_ge_0.20": angle >= 0.20})
    output = {}
    for name, valid in cut.items():
        included = rows.filter(pl.Series(valid))
        r02 = baseline[valid[ts > FIT_END]]
        output[name] = {
            "rows": int(valid.sum()),
            "feeds": int(np.unique(feed[valid]).size),
            "positives": int(y[valid].sum()),
            "cohorts": {
                key: {
                    "candidates": int((mask & valid).sum()),
                    "feeds": int(np.unique(feed[mask & valid]).size),
                    "positives": int(y[mask & valid].sum()),
                }
                for key, mask in flags.items()
            },
            "l2_percentiles_given_bytes_change": np.quantile(angle[valid & flags["bytes_changed"]], [0.1, 0.5, 0.9]).tolist(),
            "restricted_oracle_gain": {
                key: oracle(included, r02, flags[key][valid])
                for key in ("bytes_changed", "angular_nonzero", "angular_ge_0.10", "angular_ge_0.20")
            },
        }
    return output


def history_context(recent_feeds, current):
    output = np.zeros((recent_feeds.height, 2, current.shape[1]), dtype=np.float32)
    for row, (_, user, items, index) in enumerate(recent_feeds.iter_rows()):
        output[row, 0] = np.asarray(user, dtype=np.float32)
        index = np.asarray(index, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)
        valid = np.flatnonzero((index >= 0) & (items > 0))
        if len(valid):
            _, first = np.unique(items[valid], return_index=True)
            selected = valid[first]
            weight = np.exp2(-selected / 12)
            output[row, 1] = weight @ unit(current[index[selected]])
    return unit(output.reshape(-1, current.shape[1])).reshape(output.shape)


def profile_directions(rows, recent_feeds, current, drift, subset, delta, new_unit):
    subset_take = (drift["vector_direction_l2"][subset] > DRIFT_MIN) & drift["same_category"][subset]
    subset, delta, new_unit = subset[subset_take], delta[subset_take], new_unit[subset_take]
    selection = rows[subset]
    count = selection["old_views"].to_numpy()
    category = selection["category_id"].to_numpy()
    item = selection["item_id"].to_numpy()
    magnitude = drift["vector_direction_l2"][subset]
    time = selection["timestamp"].to_numpy()
    is_fit = time <= FIT_END
    support = np.floor(np.log2(count)).astype(np.int32)
    size_bin = np.digitize(magnitude, ANGLE_BINS)
    position = np.searchsorted(recent_feeds["feed_id"].to_numpy(), selection["feed_id"].to_numpy())
    contexts = history_context(recent_feeds, current)[position]
    groups = list(zip(category, support, size_bin))
    banks = defaultdict(dict)
    for index in np.flatnonzero(is_fit):
        banks[groups[index]].setdefault(item[index], index)
    banks = {key: np.array(list(entries.values()), dtype=np.int64) for key, entries in banks.items()}

    rng = np.random.default_rng(89073)
    placebo = np.full(len(subset), -1, dtype=np.int64)
    for index, group in enumerate(groups):
        choices = banks.get(group)
        if choices is None:
            continue
        if len(choices) == 1 and item[choices[0]] == item[index]:
            continue
        offset = rng.integers(len(choices))
        choice = choices[offset]
        if item[choice] == item[index]:
            choice = choices[(offset + 1) % len(choices)]
        placebo[index] = choice

    participating = (placebo >= 0) & np.any(contexts != 0, axis=(1, 2))
    subset = subset[participating]
    comparison = placebo[participating]
    context = contexts[participating]
    magnitude = magnitude[participating]
    transfer = delta[comparison] * (magnitude / np.linalg.norm(delta[comparison], axis=1))[:, None]
    np.testing.assert_allclose(np.linalg.norm(transfer, axis=1), magnitude, atol=1e-7, rtol=1e-5)
    duration = (time - selection["old_time"].to_numpy())[participating] / 86400
    known = np.any(context != 0, axis=2)
    cosine = np.einsum("ncd,nd->nc", context, new_unit[participating])
    signal = np.einsum("ncd,nd->nc", context, delta[participating])
    pseudo = np.einsum("ncd,nd->nc", context, transfer)
    control = np.column_stack((np.ones(len(subset)), magnitude, np.log1p(count[participating]), np.log1p(duration), known, cosine))
    return subset, control, signal, pseudo


def evaluate(rows, score, features):
    feed, item, target, timestamp, user = (rows[k].to_numpy() for k in (*KEYS, "target", "timestamp", "user_id"))
    old = timestamp <= FIT_END
    _, train_starts, train_count = np.unique(feed[old], return_index=True, return_counts=True)
    teacher = load_scores(rows.filter(pl.Series(old)), True)
    fit_rank = np.column_stack([ordinal(feed[old], item[old], x) for x in teacher.T]).mean(1)
    pct = np.empty(len(feed), dtype=np.float32)
    pct[old] = (fit_rank - 0.5) / np.repeat(train_count, train_count)
    _, starts, counts = np.unique(feed[~old], return_index=True, return_counts=True)
    pct[~old] = (score - 0.5) / np.repeat(counts, counts)
    cluster = np.where(user[~old][starts] > 0, user[~old][starts], -feed[~old][starts].astype(np.int64) - 1)
    r02 = per_feed_ndcg(feed[~old], target[~old], score)[1]
    metrics = {"r02": r02}
    active, common, true, placebo = features
    fitted = {}
    for name, additions in (("control", common), ("direction", np.column_stack((common, true))), ("placebo", np.column_stack((common, placebo)))):
        scale = additions[old[active]].std(axis=0).clip(0.10)
        x = np.zeros((len(feed), 1 + additions.shape[1]), dtype=np.float32)
        x[:, 0] = 4 * pct
        x[active, 1:] = additions / scale
        coefficient = fit_logit(x[old], train_starts, train_count, target[old])
        if coefficient[0] <= 0:
            raise ValueError("Fitted model must keep the r02 order of untouched candidates")
        fitted[name] = {"rank": float(coefficient[0]), "features": (coefficient[1:] / scale).tolist()}
        prediction = ordinal(feed[~old], item[~old], x[~old] @ coefficient)
        metrics[name] = per_feed_ndcg(feed[~old], target[~old], prediction)[1]

    early = timestamp[~old][starts] <= TUNE_END
    output = {"coefficients": fitted}
    for name, choice, limit in (("early", early, timestamp <= TUNE_END), ("late", ~early, timestamp > TUNE_END)):
        used = active[(limit & ~old)[active]]
        output[name] = {
            "matched_changed_rows": len(used),
            "matched_changed_feeds": int(np.unique(feed[used]).size),
            "matched_changed_positives": int(target[used].sum()),
            "ndcg": {key: float(v[choice].mean()) for key, v in metrics.items()},
            "direction_vs": {
                key: paired_statistics((metrics["direction"] - value)[choice], cluster[choice])
                for key, value in metrics.items() if key != "direction"
            },
        }
    return output


def main():
    production, current, feeds = prepare()
    prior_vector = load_vectors(TRAIN)
    current_vector = load_vectors(VAL)
    within = {"production": split_versions(production, prior_vector), "randomized": split_versions(current, current_vector)}
    del production
    score = check_r02_rows(current)
    drift, subset, delta, new_unit = get_drift(current, prior_vector, current_vector)
    outcomes = {"within_split": within, "coverage": inventory(current, drift, score)}
    (HERE / "inventory.json").write_text(json.dumps(outcomes, indent=2, allow_nan=False) + "\n")
    print(json.dumps(outcomes, allow_nan=False), flush=True)
    if outcomes["coverage"]["late"]["cohorts"]["angular_nonzero"]["candidates"] / outcomes["coverage"]["late"]["rows"] >= 0.01:
        features = profile_directions(current, feeds, current_vector, drift, subset, delta, new_unit)
        outcomes["paired_fit"] = evaluate(current, score, features)
        (HERE / "results.json").write_text(json.dumps(outcomes, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
