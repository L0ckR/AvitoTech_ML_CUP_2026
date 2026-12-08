"""Measure transfer of exact production pair preferences to randomized slates."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    PREPARED,
    R02,
    TUNE_END,
    design,
    load_frame,
    score_frame,
)

PREFIX = 12


def edges():
    frame, nn = load_frame()
    d = design(frame, nn)
    feed = frame["feed_id"].to_numpy()
    size = d["groups"][d["row_group"]]
    row = np.arange(len(frame))
    rank = size + 1 - d["exact_r02"].astype(np.int64)
    reduced = pl.DataFrame({
        "feed_id": feed, "item_id": frame["item_id"], "rank": rank, "row": row,
    }).filter((pl.col("rank") <= PREFIX) & (pl.col("item_id") > 0))
    first = reduced.filter(pl.col("rank") == 1).select(
        "feed_id", pl.col("item_id").alias("first"), pl.col("row").alias("first_row")
    )
    challenge = reduced.filter(pl.col("rank") > 1).join(
        first, on="feed_id", how="inner", validate="m:1"
    ).with_columns(
        pl.min_horizontal("first", "item_id").alias("a"),
        pl.max_horizontal("first", "item_id").alias("b"),
        (pl.col("item_id") > pl.col("first")).alias("challenger_is_b"),
    ).sort("feed_id", "rank")
    return frame, d, challenge


def production(targets, first_randomized):
    paths = sorted((PREPARED / "train").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected 64 prepared production parts")
    endpoints = pl.concat([targets["a"], targets["b"]]).unique()
    source = pl.scan_parquet(paths).select("feed_id", "item_id", "pos", "target", "timestamp")
    last = source.select(pl.col("timestamp").max()).collect().item()
    if last >= first_randomized:
        raise ValueError("Production comparison records must precede all randomized slates")
    slate = source.select("feed_id", "pos").group_by("feed_id").agg(pl.col("pos").max().alias("end"))
    rows = (
        source.filter(pl.col("item_id").is_in(endpoints.implode()))
        .group_by("feed_id", "item_id")
        .agg(pl.col("target").n_unique().alias("outcomes"), pl.col("target").first(),
             pl.col("pos").min())
        .filter(pl.col("outcomes") == 1)
        .join(slate, on="feed_id", how="left", validate="m:1")
        .with_columns((pl.col("end") - pl.col("pos")).alias("to_end"))
        .collect()
    )
    marginal = rows.group_by("item_id").agg(pl.len().alias("trials"), pl.col("target").sum().alias("hits"))
    p_rate = float(rows["target"].mean())
    edge_keys = targets.select("a", "b").unique()
    all_a = rows.select("feed_id", pl.col("item_id").alias("a"), pl.col("pos").alias("pos_a"),
                        pl.col("target").alias("y_a"), pl.col("to_end").alias("end_a"))
    all_b = rows.select("feed_id", pl.col("item_id").alias("b"), pl.col("pos").alias("pos_b"),
                        pl.col("target").alias("y_b"), pl.col("to_end").alias("end_b"))
    witnessed = edge_keys.join(all_a, on="a", how="inner").join(
        all_b, on=("feed_id", "b"), how="inner", validate="m:1"
    )
    n_all = len(witnessed)
    summary = (
        witnessed.group_by("a", "b").agg(
            pl.len().alias("shared"),
            pl.col("y_a").sum().alias("hits_a"),
            pl.col("y_b").sum().alias("hits_b"),
            (pl.col("y_a") != pl.col("y_b")).sum().alias("discordant"),
            ((pl.col("y_a") == 1) & (pl.col("y_b") == 0)).sum().alias("won_a"),
            ((pl.col("y_a") == 1) & (pl.col("y_b") == 0) & (pl.col("pos_a") < pl.col("pos_b"))).sum().alias("a_when_before"),
            ((pl.col("y_a") == 1) & (pl.col("y_b") == 0) & (pl.col("pos_a") > pl.col("pos_b"))).sum().alias("a_when_after"),
            ((pl.col("y_a") != pl.col("y_b")) & (pl.col("pos_a") < pl.col("pos_b"))).sum().alias("disc_a_before"),
            ((pl.col("y_a") != pl.col("y_b")) & (pl.col("pos_a") > pl.col("pos_b"))).sum().alias("disc_a_after"),
            ((pl.col("y_a") != pl.col("y_b")) & (pl.col("end_a") >= 4) & (pl.col("end_b") >= 4)).sum().alias("disc_nonterminal"),
        )
    )
    joined = targets.join(
        summary, on=["a", "b"], how="left", validate="m:1", maintain_order="left"
    )
    for end in ("a", "b"):
        joined = joined.join(
            marginal.rename({"item_id": end, "trials": f"trials_{end}", "hits": f"all_hits_{end}"}),
            on=end, how="left", validate="m:1", maintain_order="left",
        )
    nulls = [name for name in joined.columns if name not in targets.columns]
    joined = joined.with_columns(pl.col(nulls).fill_null(0))
    report = {
        "source_parts": len(paths), "source_latest": last, "unique_endpoint_ids": len(endpoints),
        "source_endpoint_rows": len(rows), "unique_edges": len(edge_keys),
        "production_observed_edge_occurrences": n_all, "unique_coexposed_edges": len(summary),
        "unique_discordant_edges": int((summary["discordant"] > 0).sum()),
        "endpoint_rate": p_rate,
    }
    return joined, report


def source_scores(s, base_rate):
    trials = {side: s[f"trials_{side}"].to_numpy().astype(np.float64) for side in ("a", "b")}
    count = s["shared"].to_numpy().astype(np.float64)

    def marginal(side):
        numerator = s[f"all_hits_{side}"].to_numpy() - s[f"hits_{side}"].to_numpy()
        return (numerator + 16 * base_rate) / (trials[side] - count + 16)

    contrast = logit(marginal("b")) - logit(marginal("a"))
    reversed_link = s["challenger_is_b"].to_numpy()
    sign = np.where(reversed_link, 1, -1)
    marginal_score = sign * contrast
    d = s["discordant"].to_numpy().astype(np.float64)
    w = s["won_a"].to_numpy().astype(np.float64)
    raw = sign * (d - 2 * w) / (d + 4)
    expected_b = expit(contrast)
    independent = sign * (d - w - d * expected_b) / (d + 4)
    n1, n2 = (s[name].to_numpy().astype(np.float64) for name in ("disc_a_before", "disc_a_after"))
    h1, h2 = (s[name].to_numpy().astype(np.float64) for name in ("a_when_before", "a_when_after"))
    p1 = (n1 - h1 + 2 * expected_b) / (n1 + 2)
    p2 = (n2 - h2 + 2 * expected_b) / (n2 + 2)
    balanced = sign * (0.5 * (p1 + p2) - expected_b)
    return {
        "item_marginal": marginal_score,
        "raw_pair": raw,
        "item_adjusted_pair": independent,
        "order_balanced_pair": balanced,
    }


def oracle_by_feed(row_group, score, selected, feed_count):
    result = np.zeros(feed_count, dtype=np.float64)
    np.maximum.at(result, row_group[selected], score[selected])
    return result


def diagnostic(d, joined, p_report):
    first, candidate = (joined[k].to_numpy() for k in ("first_row", "row"))
    target = d["candidate_labels"]
    delta = target[candidate] - target[first]
    vote = delta > 0
    equivalent = delta == 0
    corpus_scores = source_scores(joined, p_report["endpoint_rate"])
    group = d["row_group"][candidate]
    gain = delta * (1 - 1 / np.log2(joined["rank"].to_numpy() + 1.)) / d["idcg"][group]
    corpus_masks = {
        "any_shared": joined["shared"].to_numpy() > 0,
        "any_discordant": joined["discordant"].to_numpy() > 0,
        "two_or_more_discordant": joined["discordant"].to_numpy() >= 2,
        "both_orders_discordant": (joined["disc_a_before"].to_numpy() > 0) & (joined["disc_a_after"].to_numpy() > 0),
        "any_nonterminal_discordant": joined["disc_nonterminal"].to_numpy() > 0,
    }
    times = d["times"]
    waves = {
        "fit": times <= FIT_END,
        "early": (times > FIT_END) & (times <= TUNE_END),
        "late": times > TUNE_END,
    }
    report = {}
    for name, feed_mask in waves.items():
        use = feed_mask[group]
        result = {
            "feeds": int(feed_mask.sum()), "possible_pairs": int(use.sum()),
            "support": {},
        }
        for scope, available in corpus_masks.items():
            rows = available & use
            effective = rows & ~equivalent
            score_map = {}
            if effective.any():
                for feature, scores in {"r02": np.full(len(candidate), -1.), **corpus_scores}.items():
                    pred = scores[effective]
                    correct = (pred > 0) == vote[effective]
                    score_map[feature] = float(np.where(pred == 0, .5, correct).mean())
            oracle = oracle_by_feed(group, gain, rows, len(times))
            result["support"][scope] = {
                "pairs": int(rows.sum()), "feeds": int(np.unique(group[rows]).size),
                "discordant_R_pairs": int(effective.sum()),
                "positive_swaps_present": int((rows & (gain > 0)).sum()),
                "oracle_delta_ndcg": float(oracle[feed_mask].mean()),
                "held_R_pair_accuracy": score_map,
            }
        report[name] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the exact-edge results JSON")
    args = parser.parse_args()
    frame, d, pairs = edges()
    times = d["times"]
    after_fit = times > FIT_END
    sizes = ((~after_fit).sum(), (after_fit & (times <= TUNE_END)).sum(), (times > TUNE_END).sum())
    if sizes != (7543, 2069, 4811):
        raise ValueError("Unexpected official randomized split")
    held = after_fit[d["row_group"]]
    comparison = score_frame(R02 / "ensemble-validation.parquet", frame.filter(held))
    np.testing.assert_array_equal(comparison.to_numpy(), d["exact_r02"][held])
    joined, p = production(pairs, int(times.min()))
    print(p, flush=True)
    r = diagnostic(d, joined, p)
    args.output.write_text(json.dumps({"production": p, "randomized": r}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
