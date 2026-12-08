"""Test train-only observations of listing age, vector updates, and exact-vector peers."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from measure import (
    FIT_END,
    HERE,
    KEYS,
    R02,
    TRAIN,
    TUNE_END,
    VAL,
    design,
    fit_logit,
    load_vectors,
    ordinal,
    paired_statistics,
    per_feed_ndcg,
    unit,
)
from joint_analysis import holm

ITEM = "item_id"
IDX = "item_id__embedding_idx"
HASH = ["fingerprint_a", "fingerprint_b"]
CONTROL = ("log_views", "past_seen")
FEATURES = {
    "freshness": ("item_age_last", "item_observed_span"),
    "version": ("previous_vector", "version_similarity", "version_exact"),
    "exact_peers": ("peer_count", "peer_age"),
}


def fingerprints(vectors, indices):
    """Hash a 128-byte vector twice for matching; never compare anonymous indices across parts."""
    unique, inverse = np.unique(indices, return_inverse=True)
    results = np.zeros((len(unique), 2), dtype=np.uint64)
    rng = np.random.default_rng(139)
    salts = rng.integers(0, np.iinfo(np.uint64).max, (2, 16), dtype=np.uint64) | 1
    for start in range(0, len(unique), 65536):
        region = slice(start, start + 65536)
        x = unique[region]
        available = x >= 0
        values = np.zeros((len(x), 128), dtype=np.int8)
        values[available] = vectors[x[available]]
        words = values.view("<u8")
        for col, salt in enumerate(salts):
            mixed = words * salt[None, :]
            mixed ^= mixed >> 32
            results[region, col] = mixed.sum(1)
    return results[inverse]


def attach_hashes(frame, vectors, column):
    values = fingerprints(vectors, frame[column].to_numpy())
    return frame.with_columns(
        [pl.Series(name, data) for name, data in zip(HASH, values.T)]
    )


def build_history():
    files = sorted((TRAIN / "impressions").glob("*.parquet"))
    if len(files) != 16:
        raise ValueError("This experiment uses precisely the 16 archived shards")
    previous = (
        pl.scan_parquet(files)
        .select(ITEM, IDX, "timestamp")
        .explode(ITEM, IDX)
        .filter(pl.col(ITEM) > 0)
        .group_by(ITEM)
        .agg(
            pl.len().alias("views"),
            pl.col("timestamp").min().alias("first_seen"),
            pl.col("timestamp").max().alias("last_seen"),
            pl.col(IDX)
            .sort_by(pl.col(IDX) >= 0, "timestamp", IDX)
            .last()
            .alias("old_index"),
        )
        .collect()
    )
    historical_vectors = load_vectors(TRAIN)
    previous = attach_hashes(previous, historical_vectors, "old_index")
    peers = (
        previous.filter(pl.any_horizontal(pl.col(HASH) != 0))
        .group_by(HASH)
        .agg(
            pl.len().alias("group_size"),
            pl.col(ITEM).sort_by("last_seen", ITEM).last().alias("last_peer"),
            pl.col("last_seen").max().alias("last_seen_peer"),
            pl.col("last_seen")
            .sort(descending=True)
            .get(1, null_on_oob=True)
            .alias("second_seen_peer"),
            pl.col("old_index").sort_by("last_seen", ITEM).last().alias("peer_index"),
        )
    )
    return previous, peers, historical_vectors


def load_validation():
    files = sorted((VAL / "impressions").glob("*.parquet"))
    return (
        pl.scan_parquet(files)
        .select(*KEYS, "timestamp", "user_id", "target", IDX)
        .explode(ITEM, IDX, "target")
        .sort(KEYS)
        .collect()
    )


def compare_vectors(values, historical_vectors, validation_vectors):
    old = values["old_index"].fill_null(-1).to_numpy()
    peer = values["peer_index"].fill_null(-1).to_numpy()
    new = values[IDX].to_numpy()
    version = (old >= 0) & (new >= 0)
    similarity = np.zeros(len(values), dtype=np.float32)
    identical = np.zeros(len(values), dtype=bool)
    for take in np.array_split(np.flatnonzero(version), 16):
        present = validation_vectors[new[take]]
        earlier = historical_vectors[old[take]]
        similarity[take] = (
            (unit(present.astype(np.float32)) * unit(earlier.astype(np.float32)))
            .sum(1)
            .clip(-1, 1)
        )
        identical[take] = (present == earlier).all(1)
    eligible = np.flatnonzero(peer >= 0)
    for take in np.array_split(eligible, 16):
        if not np.array_equal(
            validation_vectors[new[take]], historical_vectors[peer[take]]
        ):
            raise ValueError("Fingerprint collision")
    return values.with_columns(
        pl.Series("previous_vector", version),
        pl.Series("version_similarity", similarity),
        pl.Series("version_exact", identical),
    )


def make_features():
    previous, peers, historical_vectors = build_history()
    validation_vectors = load_vectors(VAL)
    val = attach_hashes(load_validation(), validation_vectors, IDX)
    if previous["last_seen"].max() >= val["timestamp"].min():
        raise ValueError("Previous observations must precede evaluation feeds")
    joined = (
        val.join(previous.drop(HASH), on=ITEM, how="left", validate="m:1")
        .join(peers, on=HASH, how="left", validate="m:1")
        .sort(KEYS)
    )
    joined = compare_vectors(joined, historical_vectors, validation_vectors)
    early_index = joined["old_index"].fill_null(-1).to_numpy()
    same_signature = joined["version_exact"].to_numpy()
    if np.any(same_signature & (early_index < 0)):
        raise ValueError("Unexpected equal vector without previous listing")
    age_peer = (
        pl.when(pl.col(ITEM) == pl.col("last_peer"))
        .then("second_seen_peer")
        .otherwise("last_seen_peer")
    )
    day = 86400
    return joined.with_columns(
        pl.col("views").fill_null(0).log1p().alias("log_views"),
        pl.col("views").is_not_null().alias("past_seen"),
        ((pl.col("timestamp") - pl.col("last_seen")) / day)
        .fill_null(-1)
        .alias("item_age_last"),
        ((pl.col("last_seen") - pl.col("first_seen")) / day)
        .fill_null(-1)
        .alias("item_observed_span"),
        (
            pl.col("group_size").fill_null(0).cast(pl.Int32)
            - (pl.col("version_exact") & pl.col("group_size").is_not_null()).cast(
                pl.Int32
            )
        ).alias("peer_count"),
        ((pl.col("timestamp") - age_peer) / day).fill_null(-1).alias("peer_age"),
    )


def evaluate_features(frame):
    fit = frame.filter(pl.col("timestamp") <= FIT_END)
    val = frame.filter(pl.col("timestamp") > FIT_END)
    selected = [*CONTROL, *(name for group in FEATURES.values() for name in group)]
    a, _, train_starts, train_counts = design(fit, True, selected)
    b, r02, starts, _ = design(val, False, selected)
    base = list(range(5 + len(CONTROL)))
    models = {"control": base, "combined": list(range(a.shape[1]))}
    models.update(
        {
            name: base + [5 + selected.index(column) for column in cols]
            for name, cols in FEATURES.items()
        }
    )
    label = fit["target"].to_numpy()
    feed, item = [val[k].to_numpy() for k in KEYS]
    ranks, coefficients = {"r02": ordinal(feed, item, r02)}, {}
    reference = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    np.testing.assert_array_equal(ranks["r02"], reference["score"].to_numpy())
    for name, columns in models.items():
        coef = fit_logit(a[:, columns], train_starts, train_counts, label)
        ranks[name] = ordinal(feed, item, b[:, columns] @ coef)
        coefficients[name] = coef.tolist()

    y = val["target"].to_numpy()
    quality = {
        name: per_feed_ndcg(feed, y, prediction)[1]
        for name, prediction in ranks.items()
    }
    user = val["user_id"].to_numpy()[starts]
    clusters = np.where(user > 0, user, -feed.astype(np.int64)[starts] - 1)
    early = val["timestamp"].to_numpy()[starts] <= TUNE_END
    out = {}
    for name, mask in (("early", early), ("late", ~early)):
        current = val.filter((pl.col("timestamp") <= TUNE_END) == (name == "early"))
        coverage = {
            "rows": current.height,
            "item_seen_fraction": current["past_seen"].mean(),
            "version_fraction": current["previous_vector"].mean(),
            "exact_vector_among_version": current.filter(pl.col("previous_vector"))[
                "version_exact"
            ].mean(),
            "different_id_peer_fraction": (current["peer_count"] > 0).mean(),
            "different_id_peer_existing_listing_fraction": current.filter(
                pl.col("past_seen")
            )
            .select((pl.col("peer_count") > 0).mean())
            .item(),
        }
        metrics = {}
        for model in models:
            metrics[model] = {
                against: paired_statistics(
                    (quality[model] - quality[against])[mask], clusters[mask]
                )
                for against in ("r02", "control")
                if model != against
            }
        out[name] = {
            "coverage": coverage,
            "ndcg": {key: float(score[mask].mean()) for key, score in quality.items()},
            "comparisons": metrics,
        }
    hypotheses = ["combined", *FEATURES]
    pvals = []
    for model in hypotheses:
        values = [
            gain for s in out.values() for gain in s["comparisons"][model].values()
        ]
        pvals.append(
            max(row["p_signflip_two_sided"] for row in values)
            if all(row["delta_ndcg"] > 0 for row in values)
            else 1.0
        )
    return {
        "evaluation": out,
        "adjusted_p": dict(zip(hypotheses, holm(pvals).tolist())),
        "weights": coefficients,
    }


if __name__ == "__main__":
    features = make_features()
    print(
        features.select(
            pl.col("past_seen").mean(), (pl.col("peer_count") > 0).mean()
        ).to_dicts(),
        flush=True,
    )
    results = evaluate_features(features)
    (HERE / "freshness-results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {name: record["ndcg"] for name, record in results["evaluation"].items()}
        ),
        flush=True,
    )
