"""Fit matched OOF residuals and evaluate larger production priors on both waves."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measure import (
    FIT_END,
    KEYS,
    R02,
    ROOT,
    TUNE_END,
    VAL,
    design,
    fit_logit,
    ordinal,
    paired_statistics,
    per_feed_ndcg,
)
from joint_analysis import holm

OLD_PRIORS = ("item_log_views", "item_engagement", "item_log_history_users")
BASE_COLUMNS = ("full_seen", "full_log_views")
NEW_COLUMNS = {
    "volume": BASE_COLUMNS,
    "absolute": (*BASE_COLUMNS, "full_absolute_engagement"),
    "context": (*BASE_COLUMNS, "full_context_engagement"),
    "context_trend": (
        *BASE_COLUMNS,
        "full_context_engagement",
        "age_last",
        "observed_span",
        "recent_view_share",
        "recent_context_engagement",
    ),
}


def candidates(root, has_target):
    cols = (*KEYS, "timestamp", "user_id")
    exploded = ["item_id"]
    if has_target:
        cols = (*cols, "target")
        exploded.append("target")
    paths = sorted((root / "impressions").glob("*.parquet"))
    return pl.scan_parquet(paths).select(cols).explode(exploded).sort(KEYS).collect()


def with_priors(frame, item_stats, recent_proportion, old):
    joined = (
        frame.join(old, on="item_id", how="left", validate="m:1")
        .join(item_stats, on="item_id", how="left", validate="m:1")
        .sort(KEYS)
    )
    views = pl.col("views").fill_null(0)
    recent_views = pl.col("recent_views").fill_null(0)
    clicks = pl.col("clicks").fill_null(0)
    recent_clicks = pl.col("recent_clicks").fill_null(0)
    return joined.with_columns(
        pl.col("item_log_views", "item_log_history_users").fill_null(0),
        pl.col("item_engagement").fill_null(1),
        (views > 0).alias("full_seen"),
        views.log1p().alias("full_log_views"),
        ((clicks + 3) / (pl.col("expected_absolute").fill_null(0) + 3))
        .log()
        .alias("full_absolute_engagement"),
        ((clicks + 3) / (pl.col("expected_context").fill_null(0) + 3))
        .log()
        .alias("full_context_engagement"),
        ((recent_clicks + 3) / (pl.col("recent_expected_context").fill_null(0) + 3))
        .log()
        .alias("recent_context_engagement"),
        ((pl.col("timestamp") - pl.col("last_seen")) / 86400)
        .fill_null(-1)
        .alias("age_last"),
        ((pl.col("last_seen") - pl.col("first_seen")) / 86400)
        .fill_null(-1)
        .alias("observed_span"),
        ((recent_views + 2 * recent_proportion) / ((views + 2) * recent_proportion))
        .log()
        .alias("recent_view_share"),
    )


def coverage(frame):
    return {
        "rows": len(frame),
        "covered_candidate_fraction": frame["full_seen"].mean(),
        "at_least_two_prior_impressions_fraction": (
            frame["views"].fill_null(0) >= 2
        ).mean(),
        "at_least_one_prior_action_fraction": (
            frame["clicks"].fill_null(0) >= 1
        ).mean(),
        "observed_in_recent_window_fraction": (
            frame["recent_views"].fill_null(0) > 0
        ).mean(),
        "covered_in_legacy_priors_fraction": (frame["item_log_views"] > 0).mean(),
    }


def analyze(table):
    names = [
        *OLD_PRIORS,
        *dict.fromkeys(name for cols in NEW_COLUMNS.values() for name in cols),
    ]
    training = table.filter(pl.col("timestamp") <= FIT_END)
    validation = table.filter(pl.col("timestamp") > FIT_END)
    x_fit, _, start_fit, count_fit = design(training, True, names)
    x_eval, raw_r02, starts, _ = design(validation, False, names)
    keys = validation.select(KEYS)
    feed, item, y, time, user = (
        validation[col].to_numpy() for col in (*KEYS, "target", "timestamp", "user_id")
    )
    first = list(range(5 + len(OLD_PRIORS)))
    columns = {
        "legacy_control": first,
        **{
            name: first + [5 + names.index(col) for col in new_cols]
            for name, new_cols in NEW_COLUMNS.items()
        },
    }
    pred = {"r02": ordinal(feed, item, raw_r02)}
    expected = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not keys.equals(expected.select(KEYS)):
        raise ValueError("r02 validation keys changed")
    np.testing.assert_array_equal(pred["r02"], expected["score"].to_numpy())
    coefficients = {}
    train_y = training["target"].to_numpy()
    for arm, idx in columns.items():
        weight = fit_logit(x_fit[:, idx], start_fit, count_fit, train_y)
        logits = x_eval[:, idx] @ weight
        pred[arm] = ordinal(feed, item, logits)
        coefficients[arm] = weight.tolist()
    ranked = {name: per_feed_ndcg(feed, y, values)[1] for name, values in pred.items()}
    clusters = np.where(
        user[starts] > 0, user[starts], -feed[starts].astype(np.int64) - 1
    )
    early = time[starts] <= TUNE_END
    results = {}
    for split, selected, comp in (
        ("early", early, pl.col("timestamp") <= TUNE_END),
        ("late", ~early, pl.col("timestamp") > TUNE_END),
    ):
        results[split] = {
            "coverage": coverage(validation.filter(comp)),
            "ndcg": {
                name: float(scores[selected].mean()) for name, scores in ranked.items()
            },
            "comparisons": {
                name: {
                    control: paired_statistics(
                        (ranked[name] - ranked[control])[selected], clusters[selected]
                    )
                    for control in ("r02", "legacy_control")
                    if control != name
                }
                for name in columns
            },
        }
    raw_p = []
    for arm in NEW_COLUMNS:
        matched = [
            record
            for data in results.values()
            for record in data["comparisons"][arm].values()
        ]
        raw_p.append(
            max(entry["p_signflip_two_sided"] for entry in matched)
            if all(entry["delta_ndcg"] > 0 for entry in matched)
            else 1.0
        )
    report = {
        "validation": results,
        "control_features": list(OLD_PRIORS),
        "variant_features": NEW_COLUMNS,
        "adjusted_p": dict(zip(NEW_COLUMNS, holm(raw_p).tolist())),
        "coefficients": coefficients,
    }
    per_feed = pl.DataFrame(
        {"feed_id": feed[starts], "early": early, "user_cluster": clusters, **ranked}
    )
    return report, per_feed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-dir", type=Path, required=True)
    parser.add_argument("--val", type=Path, default=VAL)
    parser.add_argument(
        "--test", type=Path, default=Path("/tmp/avito-ml-cup-2026/neural-raw/test")
    )
    parser.add_argument(
        "--old-priors", type=Path, default=ROOT / "solution/item_priors.parquet"
    )
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    aggregates = pl.read_parquet(args.aggregate_dir / "item-aggregates.parquet")
    stats = json.loads((args.aggregate_dir / "item-aggregates.json").read_text())
    summary = stats["coverage"]
    if (
        len(aggregates) != summary["matched_distinct_items"]
        or aggregates["views"].sum() != summary["matched_observations"]
    ):
        raise ValueError("Aggregate table and manifest disagree")
    recent = summary["recent_candidate_rows"] / summary["production_candidate_rows"]
    if not 0 < recent < 1:
        raise ValueError("Invalid recent time share in source log")
    old = pl.read_parquet(args.old_priors, columns=["item_id", *OLD_PRIORS])
    val = candidates(args.val, has_target=True)
    test = candidates(args.test, has_target=False)
    if summary["latest_observation"] >= min(
        val["timestamp"].min(), test["timestamp"].min()
    ):
        raise ValueError("Feature bank contains observations at or after evaluation")
    report, per_feed = analyze(with_priors(val, aggregates, recent, old))
    report["test_coverage"] = coverage(with_priors(test, aggregates, recent, old))
    report["data_source"] = summary
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    per_feed.write_parquet(args.output / "per_feed.parquet")
    print(json.dumps({s: data["ndcg"] for s, data in report["validation"].items()}))


if __name__ == "__main__":
    main()
