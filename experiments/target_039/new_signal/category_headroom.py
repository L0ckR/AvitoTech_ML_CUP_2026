"""Describe which within-category ranking errors late interaction can touch."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from positive_regimes import FIT_END, R02, SEEDS, TUNE_END, ordinal, score_frame

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "learner"))
from context import retrieve, vectors

RAW = Path("/tmp/avito-model-plan/real_val")
WINDOWS = (8, 32, 128, 256)
TOP = (10, 30, 60, 100)
CANDIDATES = ("item_id", "target", "category_id", "item_id__embedding_idx")
HISTORY = ("history__category_id", "history__item_id__embedding_idx")


def get_predictions(raw):
    keys = (
        raw.select("feed_id", *CANDIDATES[:2])
        .explode(CANDIDATES[:2])
        .sort("feed_id", "item_id")
    )
    original = score_frame(R02 / "ensemble-validation.parquet", keys).to_numpy()
    feed, item = (keys[name].to_numpy() for name in ("feed_id", "item_id"))
    logits = [
        score_frame(
            R02 / f"seed-{seed}/validation_predictions.parquet", keys
        ).to_numpy()
        for seed in SEEDS
    ]
    seed_rank = np.column_stack([ordinal(feed, item, score) for score in logits])
    mean_rank = seed_rank.mean(axis=1, dtype=np.float64)
    np.testing.assert_array_equal(original, ordinal(feed, item, mean_rank))
    return original, seed_rank, mean_rank


def cosine_max(cosines, support, window):
    masked = np.where(support[:, :window], cosines[:, :window], -np.inf)
    return masked.max(axis=1, initial=-np.inf)


def oracle_gain(category_order, discount, labels, valid):
    """Move positives before negatives among eligible slots, retaining all other ranks."""
    total = 0.0
    for order in category_order:
        eligible = order[valid[order]]
        scores = discount[eligible]
        k = labels[eligible].sum()
        total += scores[:k].sum() - np.dot(scores, labels[eligible])
    return float(total)


def updates(category_order, labels, discount):
    """Decompose stable within-category positive promotion into exact adjacent exchanges."""
    for order in category_order:
        goals = np.flatnonzero(labels[order])
        negatives = order[labels[order] == 0]
        edges = discount[order[:-1]] - discount[order[1:]]
        for pos_after, pos_before in enumerate(goals):
            crossings = edges[pos_after:pos_before]
            if len(crossings):
                yield order[pos_before], negatives[: len(crossings)], crossings


class Aggregates:
    def __init__(self):
        self.feeds = 0
        self.base = 0.0
        self.gain = 0.0
        self.improvable = 0
        self.restricted = {}
        self.exchange_sums = {}
        self.correlation_sums = {}

    def add_subset(self, kind, weight, mask):
        sums = self.exchange_sums.get(kind, [0, 0.0])
        self.exchange_sums[kind] = [
            sums[0] + np.count_nonzero(mask),
            sums[1] + weight[mask].sum(),
        ]

    def add_score(self, name, values, p, n, weight):
        available = np.isfinite(values[p]) & np.isfinite(values[n])
        if not available.any():
            return
        correct = (values[p] > values[n]).astype(float) + 0.5 * (values[p] == values[n])
        stats = self.correlation_sums.get(name, [0, 0, 0.0, 0.0])
        self.correlation_sums[name] = [
            stats[0] + available.sum(),
            stats[1] + correct[available].sum(),
            stats[2] + weight[available].sum(),
            stats[3] + np.dot(weight[available], correct[available]),
        ]

    def as_json(self):
        return {
            "feeds": self.feeds,
            "within_category_oracle": {
                "r02_ndcg": self.base / self.feeds,
                "oracle_ndcg": (self.base + self.gain) / self.feeds,
                "delta": self.gain / self.feeds,
                "improvable_feeds": self.improvable,
            },
            "restricted_oracle": {
                name: {
                    "absolute_delta": value / self.feeds,
                    "share_of_oracle_delta": value / self.gain,
                }
                for name, value in self.restricted.items()
            },
            "exchange_cohorts": {
                name: {"pairs": int(n), "share_of_oracle_delta": value / self.gain}
                for name, (n, value) in self.exchange_sums.items()
            },
            "direct_comparisons_on_r02_errors": {
                name: {
                    "pairs": int(n),
                    "share_of_oracle_delta_covered": value / self.gain,
                    "accuracy": correct / n,
                    "discount_weighted_accuracy": credited / value,
                }
                for name, (n, correct, value, credited) in self.correlation_sums.items()
            },
        }


def add_feed(
    stats,
    items,
    categories,
    labels,
    history_categories,
    x,
    hx,
    known,
    history_known,
    baseline,
    seed_rank,
    mean_rank,
):
    slots = np.lexsort((-baseline, categories))
    cuts = np.flatnonzero(categories[slots][1:] != categories[slots][:-1]) + 1
    by_category = np.split(slots, cuts)
    n_candidates = len(items)
    old_rank = n_candidates - baseline.astype(np.float64) + 1
    discount = 1.0 / np.log2(old_rank + 1.0)
    idcg = (1.0 / np.log2(np.arange(2, labels.sum() + 2))).sum()
    discount /= idcg
    total = oracle_gain(
        by_category, discount, labels, np.ones(n_candidates, dtype=bool)
    )
    stats.feeds += 1
    stats.base += np.dot(discount, labels)
    stats.gain += total
    stats.improvable += total > 1e-12
    same = (categories[:, None] == history_categories[None, :]) & (
        categories[:, None] > 0
    )
    full_support = known[:, None] & history_known[None, :]
    same_support = full_support & same
    cosines = x @ hx.T
    maxima = {f"all_{w}": cosine_max(cosines, full_support, w) for w in WINDOWS}
    maxima.update({f"same_{w}": cosine_max(cosines, same_support, w) for w in WINDOWS})
    allowed = {f"r02_top_{k}": old_rank <= k for k in TOP}
    allowed["known_candidate_category"] = categories > 0
    allowed.update(
        {f"candidate_and_history_{w}": np.isfinite(maxima[f"all_{w}"]) for w in WINDOWS}
    )
    allowed.update(
        {
            f"candidate_and_same_category_history_{w}": np.isfinite(maxima[f"same_{w}"])
            for w in WINDOWS
        }
    )
    allowed.update(
        {
            f"cosine_ge_{threshold:.2f}": maxima["all_256"] >= threshold
            for threshold in (0.65, 0.8, 0.9)
        }
    )
    for name, selection in allowed.items():
        stats.restricted[name] = stats.restricted.get(name, 0.0) + oracle_gain(
            by_category, discount, labels, selection
        )
    summed = 0.0
    for p, negatives, weight in updates(by_category, labels, discount):
        summed += weight.sum()
        both = known[p] & known[negatives]
        similarity = x[negatives] @ x[p]
        identical = (np.abs(x[negatives] - x[p]).max(axis=1) <= 1e-7) & both
        stats.add_subset("both_candidate_vectors", weight, both)
        stats.add_subset("both_candidate_directions_identical", weight, identical)
        stats.add_subset(
            "both_candidate_cosine_ge_0.95", weight, both & (similarity >= 0.95)
        )
        stats.add_subset(
            "both_candidate_cosine_ge_0.99", weight, both & (similarity >= 0.99)
        )
        gap = (mean_rank[negatives] - mean_rank[p]) / n_candidates
        for threshold in (0.02, 0.05, 0.1):
            stats.add_subset(
                f"r02_rank_gap_le_{threshold:.2f}", weight, gap <= threshold
            )
        votes = (seed_rank[negatives] > seed_rank[p]).sum(axis=1)
        for value in range(4):
            stats.add_subset(
                f"r02_seeds_preferring_negative_{value}", weight, votes == value
            )
        for name, values in maxima.items():
            stats.add_score(name, values, p, negatives, weight)
    if not np.isclose(summed, total, atol=1e-12, rtol=0):
        raise ValueError("Adjacent swap decomposition disagrees with oracle")


def main(output):
    raw = (
        pl.scan_parquet(sorted((RAW / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") > FIT_END)
        .select("feed_id", "timestamp", *CANDIDATES, *HISTORY)
        .sort("feed_id")
        .collect()
    )
    original, seed_rank, mean_rank = get_predictions(raw)
    matrix = vectors(RAW)
    stats = {"early": Aggregates(), "late": Aggregates()}
    start = 0
    for row in raw.iter_rows(named=True):
        order = np.argsort(row["item_id"])
        end = start + len(order)
        keys = np.asarray(row["item_id"])[order]
        target = np.asarray(row["target"], dtype=np.int8)[order]
        history_categories = np.asarray(row["history__category_id"])
        x, norm = retrieve(matrix, np.asarray(row["item_id__embedding_idx"])[order])
        history, history_norm = retrieve(matrix, row["history__item_id__embedding_idx"])
        pool = stats["early" if row["timestamp"] <= TUNE_END else "late"]
        add_feed(
            pool,
            keys,
            np.asarray(row["category_id"])[order],
            target,
            history_categories,
            x,
            history,
            norm > 0,
            history_norm > 0,
            original[start:end],
            seed_rank[start:end],
            mean_rank[start:end],
        )
        start = end
    if start != len(original) or [x.feeds for x in stats.values()] != [2069, 4811]:
        raise ValueError("Wrong validation feed and candidate coverage")
    report = {split: measurements.as_json() for split, measurements in stats.items()}
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {split: value["within_category_oracle"] for split, value in report.items()}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
