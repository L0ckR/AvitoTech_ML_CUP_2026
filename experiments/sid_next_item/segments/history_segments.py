"""Evaluate history and slate conditions with matched per-feed SID predictions."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(ROOT / "research/semantic_ids_20261118"),
    str(ROOT / "experiments/neural_hypotheses_20261117"),
]
from joint_analysis import holm, paired_statistics
from quantize import encode, load_vectors

FIT_END = 1790110848
BASE = ROOT / "solution/sid-next-item-20261118"
ASSETS = ROOT / "experiments/sid_pilot_20261118/sid_assets.npz"
HISTORY_LIMITS = [(0, 0), (1, 7), (8, 31), (32, 127), (128, 256)]
QUANTILE_FEATURES = (
    ("slate_size", None),
    ("history_sid_diversity", "history_valid_32"),
    ("history_coarse_concentration", "history_valid_8"),
    ("slate_full_overlap", "history_valid_8"),
    ("slate_coarse_overlap", "history_valid_8"),
    ("slate_sid_collision", None),
    ("slate_item_overlap", "history_valid_8"),
)
CONTROLS = {
    "r02": "r02",
    "shuffle": "deployment_shuffled",
    "rank_only": "deployment_rank_only",
}


def metadata(root, is_val):
    files = sorted((root / "impressions").glob("*.parquet"))
    scan = pl.scan_parquet(files)
    if is_val:
        scan = scan.filter(pl.col("timestamp") > FIT_END)
    return (
        scan.select(
            "feed_id",
            pl.col("history__item_id").list.len().alias("history_size"),
            pl.col("history__item_id").list.head(32),
            pl.col("history__item_id__embedding_idx").list.head(32),
            "item_id",
            "item_id__embedding_idx",
        )
        .sort("feed_id")
        .collect()
    )


def vector_codes(meta, root, books):
    vectors = load_vectors(root)
    listed = pl.concat(
        [
            meta[name].explode().drop_nulls()
            for name in ("item_id__embedding_idx", "history__item_id__embedding_idx")
        ]
    )
    indices = listed.filter(listed >= 0).unique().sort().to_numpy()
    if indices.max() >= len(vectors):
        raise ValueError("Embedding index out of range")
    codes = np.full(len(vectors) + 1, -1, dtype=np.int16)
    for start in range(0, len(indices), 32768):
        selected = indices[start : start + 32768]
        pair = encode(vectors[selected], books)
        valid = pair[:, 0] >= 0
        codes[selected[valid]] = 64 * pair[valid, 0] + pair[valid, 1]
    return codes


def measured_features(root, books, is_val):
    meta = metadata(root, is_val)
    expected = 6880 if is_val else 28595
    if len(meta) != expected or meta["feed_id"].n_unique() != expected:
        raise ValueError("Wrong evaluation feed keys")
    codes = vector_codes(meta, root, books)
    features = []
    for feed, length, hist_items, hist_indices, items, item_indices in meta.iter_rows():
        hist_items, items = np.asarray(hist_items), np.asarray(items)
        hist_indices, item_indices = np.asarray(hist_indices), np.asarray(item_indices)
        if (
            len(hist_items) != len(hist_indices)
            or len(items) != len(item_indices)
            or np.any(hist_indices < -1)
            or np.any(item_indices < -1)
            or not len(items)
        ):
            raise ValueError(f"Malformed list columns in feed {feed}")
        history = codes[hist_indices.astype(np.int64)]
        slate = codes[item_indices.astype(np.int64)]
        history[hist_items <= 0] = -1
        slate[items <= 0] = -1
        history_8 = history[:8][history[:8] >= 0]
        valid_history = history[history >= 0]
        valid_slate = slate[slate >= 0]
        coarse_counts = np.bincount(history_8 // 64, minlength=64)
        _, slate_counts = np.unique(valid_slate, return_counts=True)
        features.append(
            {
                "feed_id": feed,
                "history_size": length,
                "slate_size": len(items),
                "history_valid_8": len(history_8),
                "history_valid_32": len(valid_history),
                "history_sid_diversity": len(np.unique(valid_history))
                / max(1, len(valid_history)),
                "history_coarse_concentration": coarse_counts.max()
                / max(1, len(history_8)),
                "slate_full_overlap": np.isin(valid_slate, history_8).sum()
                / len(items),
                "slate_coarse_overlap": np.isin(
                    valid_slate // 64, history_8 // 64
                ).sum()
                / len(items),
                "slate_sid_collision": slate_counts[slate_counts > 1].sum()
                / len(items),
                "slate_item_overlap": np.isin(items, hist_items[hist_items > 0]).mean(),
            }
        )
    return pl.DataFrame(features)


def quantile_rules(table, early):
    rules = [
        (f"history_{low}_{high}", "history_size", low, high, None, None)
        for low, high in HISTORY_LIMITS
    ]
    constant = []
    for feature, eligibility in QUANTILE_FEATURES:
        minimum = 2 if feature.startswith("history_") else 1
        known = covered(table, eligibility, minimum)
        values = table[feature].to_numpy()
        sample = values[early & known]
        if sample.min() == sample.max():
            constant.append({"feature": feature, "value": float(sample[0])})
            continue
        low, high = np.quantile(sample, [1 / 3, 2 / 3])
        rules.append(
            (f"{feature}_low", feature, None, float(low), eligibility, minimum)
        )
        rules.append(
            (f"{feature}_high", feature, float(high), None, eligibility, minimum)
        )
    return rules, constant


def covered(table, column, minimum):
    return (
        np.ones(len(table), dtype=bool)
        if column is None
        else table[column].to_numpy() >= minimum
    )


def rule_mask(table, rule):
    _, feature, low, high, eligibility, minimum = rule
    values = table[feature].to_numpy()
    selected = covered(table, eligibility, minimum)
    if low is not None:
        selected &= values >= low
    if high is not None:
        selected &= values <= high
    return selected


def mean_differences(delta, mask):
    return {k: float(v[mask].mean()) for k, v in delta.items()}


def interaction(delta, users, mask):
    """Difference in effect between the selected and remaining feeds."""
    _, inverse = np.unique(users, return_inverse=True)
    groups = int(inverse.max() + 1)
    sums = [
        np.bincount(inverse[subset], weights=delta[subset], minlength=groups)
        for subset in (mask, ~mask)
    ]
    counts = [
        np.bincount(inverse[subset], minlength=groups) for subset in (mask, ~mask)
    ]
    rng = np.random.default_rng(666)
    samples = []
    for start in range(0, 5000, 100):
        draw = rng.integers(groups, size=(min(100, 5000 - start), groups))
        rates = [
            total[draw].sum(1) / count[draw].sum(1)
            for total, count in zip(sums, counts)
        ]
        samples.extend(rates[0] - rates[1])
    return {
        "delta_ndcg": float(delta[mask].mean() - delta[~mask].mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def analyze(table, test):
    early = table["tuning"].to_numpy()
    users = table["user_cluster"].to_numpy()
    treatment = table["deployment_behavioral"].to_numpy()
    delta = {k: treatment - table[v].to_numpy() for k, v in CONTROLS.items()}
    primary = ("r02", "shuffle")
    records, masks = [], {}
    rules, constant = quantile_rules(table, early)
    early_count = int(early.sum())
    for rule in rules:
        name, feature, low, high, eligible, minimum = rule
        mask = rule_mask(table, rule)
        early_mask, late_mask = early & mask, ~early & mask
        if early_mask.sum() < 100 or late_mask.sum() < 200:
            continue
        masks[name] = mask
        early_gains = mean_differences(delta, early_mask)
        late = {
            k: paired_statistics(v[late_mask], users[late_mask])
            for k, v in delta.items()
        }
        joint_positive = all(late[k]["delta_ndcg"] > 0 for k in primary)
        test_mask = rule_mask(test, rule)
        records.append(
            {
                "rule": name,
                "feature": feature,
                "limits": [low, high],
                "eligibility": [eligible, minimum],
                "early_feeds": int(early_mask.sum()),
                "eligible_for_gating": bool(early_mask.sum() <= 0.9 * early_count),
                "late_feeds": int(late_mask.sum()),
                "test_feeds": int(test_mask.sum()),
                "early_by_segment": early_gains,
                "early_global_selection_value": min(early_gains[k] for k in primary)
                * early_mask.sum()
                / early_count,
                "late_by_segment": late,
                "late_joint_p": max(late[k]["p_signflip_two_sided"] for k in primary)
                if joint_positive
                else 1.0,
            }
        )
    for row, corrected in zip(records, holm([row["late_joint_p"] for row in records])):
        row["late_holm_for_history_family"] = float(corrected)
    candidates = [
        row
        for row in records
        if row["eligible_for_gating"] and row["early_global_selection_value"] > 0
    ]
    base = {"rules": records, "constant_features": constant}
    if not candidates:
        return {**base, "selected": None}
    best = max(candidates, key=lambda row: row["early_global_selection_value"])
    mask = masks[best["rule"]]
    policy = {}
    for name, subset in (("early", early), ("late", ~early)):
        policy[name] = {
            "selected_feeds": int((mask & subset).sum()),
            "total_feeds": int(subset.sum()),
            "gated_vs_control": {
                k: paired_statistics((v * mask)[subset], users[subset])
                for k, v in delta.items()
            },
            "effect_outside_segment": mean_differences(delta, subset & ~mask),
            "effect_interaction": {
                k: interaction(delta[k][subset], users[subset], mask[subset])
                for k in primary
            },
        }
    return {**base, "selected": best["rule"], "policy": policy}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--val", type=Path, default=Path("/tmp/avito-model-plan/real_val")
    )
    parser.add_argument(
        "--test", type=Path, default=Path("/tmp/avito-ml-cup-2026/neural-raw/test")
    )
    parser.add_argument("--per-feed", type=Path, default=BASE / "per_feed.parquet")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    with np.load(ASSETS) as source:
        books = source["first"], source["second"]
    args.output.mkdir(parents=True, exist_ok=True)
    val, test = (
        measured_features(args.val, books, True),
        measured_features(args.test, books, False),
    )
    scores = pl.read_parquet(args.per_feed)
    result = val.join(scores, on="feed_id", validate="1:1")
    if len(result) != len(val) or result["tuning"].sum() != 2069:
        raise ValueError("Predictions do not cover the two declared validation slices")
    cuts = analyze(result, test)
    (args.output / "history-results.json").write_text(
        json.dumps(cuts, indent=2, allow_nan=False) + "\n"
    )
    result.write_parquet(args.output / "history-val.parquet")
    test.write_parquet(args.output / "history-test.parquet")
    print(
        json.dumps({"checked_rules": len(cuts["rules"]), "selected": cuts["selected"]})
    )


if __name__ == "__main__":
    main()
