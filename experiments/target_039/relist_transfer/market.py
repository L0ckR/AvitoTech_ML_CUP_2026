"""Audit cross-user reach of train-only item neighbors, with known sampling weights."""

import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
from measure import FIT_END, R02, TRAIN, TUNE_END, VAL, load_vectors
from quantize import unit

ARCHIVE = Path("/tmp/avito-fulltrain/target-039-results")
ITEM_PRIOR = ARCHIVE / "full-item-039-bundle/item-aggregates.parquet"
KEYS = ("feed_id", "item_id")
IDX = "item_id__embedding_idx"
ITEM = ("item_id", "category_id", IDX, "target")
SAMPLE_NEGATIVE = 0.05
THRESHOLDS = (0.995, 0.99, 0.98)


def make_bank():
    source = (
        pl.scan_parquet(sorted((TRAIN / "impressions").glob("*.parquet")))
        .select("timestamp", "pos", *ITEM)
        .collect()
    )
    anchors = []
    for timestamp, *fields in source.iter_rows():
        pos, ids, cats, index, target = (np.asarray(x, dtype=np.int32) for x in fields)
        candidates = (ids > 0) & (index >= 0)
        positive = np.flatnonzero((target == 1) & candidates)
        if not len(positive):
            continue
        observed = np.flatnonzero(candidates & (target == 0))
        include = list(positive)
        for j in positive:
            allowed = observed[cats[observed] == cats[j]]
            if len(allowed):
                include.append(allowed[np.abs(pos[allowed] - pos[j]).argmin()])
        anchors.append(
            np.column_stack(
                (ids[include], cats[include], index[include], target[include], np.full(len(include), timestamp))
            )
        )
    bank = pl.DataFrame(np.concatenate(anchors), schema=[*ITEM, "timestamp"], orient="row")
    bank = bank.sort("target", "timestamp", IDX).unique(
        ["item_id", "category_id"], keep="last"
    )
    return bank, source["timestamp"].max()


def evaluation():
    source = (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") > FIT_END)
        .select("feed_id", "user_id", "timestamp", *ITEM)
        .explode(*ITEM)
        .sort(KEYS)
        .collect()
    )
    score = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not score.select(*KEYS, "target").equals(source.select(*KEYS, "target")):
        raise ValueError("Held-out keys changed")
    return source.with_columns(
        pl.Series("score", score["score"]),
        pl.len().over("feed_id").alias("slate_size"),
    )


def best_cosine(queries, old, source, destination):
    size = queries.height
    scores = np.zeros(size, dtype=np.float32)
    qindex = queries[IDX].to_numpy()
    category = queries["category_id"].to_numpy()
    same_id = queries["item_id"].to_numpy()
    for code in np.unique(category):
        donor = old.filter(pl.col("category_id") == int(code))
        if donor.is_empty():
            continue
        reference = unit(source[donor[IDX].to_numpy()])
        donor_id = donor["item_id"].to_numpy()
        selected = np.flatnonzero((category == code) & (qindex >= 0))
        for offset in range(0, len(selected), 96):
            chunk = selected[offset : offset + 96]
            score = unit(destination[qindex[chunk]]) @ reference.T
            score[same_id[chunk, None] == donor_id] = -1
            scores[chunk] = score.max(1)
    return scores


def optimistic_true_promotion(whole, sampled, marked):
    hits = marked & (sampled["target"].to_numpy() == 1)
    true_keys = sampled.filter(pl.Series(hits)).select(*KEYS)
    marked = whole.join(
        true_keys.with_columns(pl.lit(True).alias("mark")), on=KEYS, how="left"
    ).sort(KEYS)["mark"].fill_null(False).to_numpy()
    y, feed, score, item = (whole[k].to_numpy() for k in ("target", "feed_id", "score", "item_id"))
    base = np.lexsort((item, -score, feed))
    ultra = np.lexsort((item, -score, ~marked, feed))
    _, starts, count = np.unique(feed, return_index=True, return_counts=True)
    rank = np.arange(len(y)) - np.repeat(starts, count)
    discounts = 1 / np.log2(2 + np.arange(count.max()))
    ideal = np.r_[0, discounts.cumsum()][np.add.reduceat(y, starts)]
    uplift = np.add.reduceat(discounts[rank] * (y[ultra] - y[base]), starts)
    return float(np.divide(uplift, ideal, out=np.zeros_like(uplift), where=ideal > 0).mean())


def summarize(whole, sampled, marked):
    y = sampled["target"].to_numpy()
    count = int(marked.sum())
    positive = int(y[marked].sum())
    negative = count - positive
    estimated = positive + negative / SAMPLE_NEGATIVE
    return {
        "actual_all_positive_matches": positive,
        "sampled_negative_matches": negative,
        "estimated_candidate_fraction": estimated / whole.height,
        "target_rate_weighted": positive / estimated if count else None,
        "target_coverage": positive / whole["target"].sum(),
        "optimistic_perfect_true_only_promotion_ndcg": optimistic_true_promotion(whole, sampled, marked),
    }


def adjusted_target_contrast(data, threshold, cold=False):
    """Compare closest-donor labels at matched geometry, popularity, and base rank."""
    past_positive, past_nonresponse = (data[k].to_numpy() for k in ("positive", "comparison"))
    strongest = np.maximum(past_positive, past_nonresponse)
    available = (strongest >= threshold) & (np.abs(past_positive - past_nonresponse) > 1e-6)
    if cold:
        available &= data["views"].is_null().to_numpy()
    cohort = data.filter(pl.Series(available)).with_columns(
        pl.Series("treatment", past_positive[available] > past_nonresponse[available]),
        pl.Series("geometry", np.digitize(strongest[available], [0.99, 0.995])),
        (1 + pl.col("views").fill_null(0)).log(2).floor().clip(upper_bound=12).cast(pl.Int8).alias("pop"),
        (4 * (pl.col("score") - 1) / pl.col("slate_size")).floor().cast(pl.Int8).alias("rank"),
    )
    matrix = cohort.select("category_id", "geometry", "pop", "rank").to_numpy()
    _, strata = np.unique(matrix, axis=0, return_inverse=True)
    if not len(strata):
        return None
    label = cohort["target"].to_numpy()
    treatment = cohort["treatment"].to_numpy().astype(np.int32)
    n = int(strata.max()) + 1
    cell = 2 * strata + treatment
    count = np.bincount(cell, minlength=2 * n).reshape(n, 2)
    kept = (count >= 2).all(1)[strata]
    if not kept.any():
        return None
    cohort = cohort.filter(pl.Series(kept))
    cell, label = cell[kept], label[kept]
    weights = np.where(label == 1, 1.0, 1.0 / SAMPLE_NEGATIVE)
    users = cohort["user_id"].to_numpy().astype(np.int64)
    feeds = cohort["feed_id"].to_numpy().astype(np.int64)
    _, cluster = np.unique(np.where(users > 0, users, -feeds - 1), return_inverse=True)
    groups = int(cluster.max()) + 1

    def contrast(observation_weights):
        denominator = np.bincount(cell, weights=observation_weights, minlength=2 * n).reshape(n, 2)
        numerator = np.bincount(cell, weights=observation_weights * label, minlength=2 * n).reshape(n, 2)
        overlap = denominator.min(1)
        if not overlap.any():
            return None
        rates = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
        return np.average(rates, weights=overlap, axis=0)

    rates = contrast(weights)
    rng = np.random.default_rng(20261119)
    deltas = []
    if label.any():
        for _ in range(2000):
            draws = np.bincount(rng.integers(groups, size=groups), minlength=groups)
            current = contrast(weights * draws[cluster])
            if current is not None:
                deltas.append(current[1] - current[0])
    return {
        "sampled_rows_in_overlap": cohort.height,
        "sampled_positive_rows_in_overlap": int(label.sum()),
        "clusters": groups,
        "positive_donor_target_rate": float(rates[1]),
        "nonresponse_donor_target_rate": float(rates[0]),
        "delta_target_rate": float(rates[1] - rates[0]),
        "ci95_cluster_bootstrap": np.quantile(deltas, [0.025, 0.975]).tolist() if deltas else None,
    }


def main():
    bank, last_train = make_bank()
    whole = evaluation()
    if last_train >= whole["timestamp"].min():
        raise ValueError("All bank records must precede evaluation")
    y = whole["target"].to_numpy()
    rng = np.random.default_rng(119702)
    sampled = whole.filter(pl.Series((y == 1) | (rng.random(len(y)) < SAMPLE_NEGATIVE)))
    seen = pl.read_parquet(ITEM_PRIOR, columns=["item_id", "views"])
    sampled = sampled.join(seen, on="item_id", how="left", validate="m:1").sort(KEYS)
    source, destination = load_vectors(TRAIN), load_vectors(VAL)
    output = {"bank_listings": {}, "last_train_timestamp": last_train, "cuts": {}}
    for name, label in (("positive", 1), ("comparison", 0)):
        donor = bank.filter(pl.col("target") == label)
        print(name, donor.height, "prior donor ids", flush=True)
        output["bank_listings"][name] = donor.height
        sampled = sampled.with_columns(
            pl.Series(name, best_cosine(sampled, donor, source, destination))
        )
    for name, sl in (
        ("early", pl.col("timestamp") <= TUNE_END),
        ("late", pl.col("timestamp") > TUNE_END),
    ):
        complete, data = whole.filter(sl), sampled.filter(sl)
        positive = data["positive"].to_numpy()
        comparison = data["comparison"].to_numpy()
        fresh = data["views"].is_null().to_numpy()
        designs = {"sampled_rows": data.height, "rows": complete.height}
        for threshold in THRESHOLDS:
            near = positive >= threshold
            control = (comparison >= threshold) & ~near
            designs[str(threshold)] = {
                "near_earlier_positive": summarize(complete, data, near),
                "near_earlier_positive_not_seen": summarize(complete, data, near & fresh),
                "near_comparison_only": summarize(complete, data, control),
                "matched_closest_donor": adjusted_target_contrast(data, threshold),
                "matched_closest_donor_not_seen": adjusted_target_contrast(data, threshold, cold=True),
            }
        output["cuts"][name] = designs
    (HERE / "market-results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
