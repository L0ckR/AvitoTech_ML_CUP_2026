"""Evaluate the single blend weight frozen on the early mid-length feeds."""

import json

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, per_feed_ndcg
from experiments.target_039.position_permutation.mid_refit import evaluate as parent
from . import tune


def evaluate_wave(early, numerator, scorer):
    rows, meta, ranks, wave = tune.load_wave(early, ("selected", "matched"))
    scores = {"incumbent": ranks["sid"]}
    for arm in ("selected", "matched"):
        scores[arm] = tune.blend_rank(rows, ranks["sid"], ranks[arm], numerator)

    segment = meta.select("feed_id", "user_cluster").sort("feed_id")
    for name, score in scores.items():
        ids, ndcg = per_feed_ndcg(rows["feed_id"].to_numpy(), rows["target"].to_numpy(), score)
        np.testing.assert_array_equal(ids, segment["feed_id"].to_numpy())
        segment = segment.with_columns(pl.Series(name, ndcg))
    result = parent.score_wave(rows, segment, scores, np.ones(len(rows), dtype=bool),
                               np.ones(len(segment), dtype=bool), scorer)

    all_feeds = wave.select("feed_id", "user_cluster", "size", "incumbent").join(
        segment.select("feed_id", pl.col("incumbent").alias("segment_sid"), "selected", "matched"),
        on="feed_id", how="left", validate="1:1")
    is_middle = all_feeds["size"].is_between(51, 119)
    np.testing.assert_array_equal(is_middle, all_feeds["segment_sid"].is_not_null())
    np.testing.assert_allclose(all_feeds["segment_sid"].filter(is_middle),
                               all_feeds["incumbent"].filter(is_middle), atol=1e-12, rtol=0)
    all_feeds = all_feeds.with_columns(pl.col("selected", "matched").fill_null(pl.col("incumbent")))
    expected = (2069, 586, 47061) if early else (4811, 1309, 105789)
    if (len(all_feeds), len(segment), len(rows)) != expected:
        raise ValueError("Incomplete evaluation wave")

    means = {name: all_feeds[name].mean() for name in scores}
    deltas = {}
    for arm, ref in parent.CONTRASTS:
        key = f"{arm}_minus_{ref}"
        deltas[key] = means[arm] - means[ref]
        np.testing.assert_allclose(deltas[key], result["comparisons"][key]["delta_ndcg"]
                                   * len(segment) / len(all_feeds), atol=1e-14, rtol=0)
    name = "early" if early else "late"
    report = {"segment": result, "all": {"feeds": len(all_feeds), "ndcg": means, "delta_ndcg": deltas}}
    return all_feeds.drop("segment_sid").with_columns(pl.lit(name).alias("wave")), report


def main():
    locked = tune.HERE / "selection.json"
    receipt_sha = digest(locked)
    receipt = json.loads(locked.read_text())
    numerator = receipt["numerator"]
    if (receipt["denominator"] != tune.DENOMINATOR or type(numerator) is not int
            or not 0 <= numerator <= tune.DENOMINATOR or receipt["source_sha256"] != digest(tune.__file__)):
        raise ValueError("Frozen weight or tuning source does not match its receipt")
    scorer = parent.previous.official_scorer()
    early, early_report = evaluate_wave(True, numerator, scorer)
    np.testing.assert_allclose(early_report["segment"]["ndcg"]["selected"], receipt["early_ndcg"],
                               atol=1e-12, rtol=0)
    late, late_report = evaluate_wave(False, numerator, scorer)
    if digest(locked) != receipt_sha:
        raise ValueError("Frozen weight changed during holdout evaluation")
    out = tune.HERE / "per_feed.parquet"
    temp = out.with_suffix(".partial")
    pl.concat([early, late]).sort("feed_id").write_parquet(temp, compression="zstd")
    temp.replace(out)
    report = {
        "selection_sha256": receipt_sha, "numerator": numerator, "denominator": tune.DENOMINATOR,
        "metric": "Full NDCG equally weighted by feed. Candidate scores have unique ordinal ranks.",
        "incumbent": "Published SID branch inside 51..119. All-feed levels use the archived common local baseline outside this segment.",
        "waves": {"early": early_report, "late": late_report},
        "per_feed_sha256": digest(out), "official_scorer_sha256": parent.previous.METRIC_HASH,
    }
    out = tune.HERE / "results.json"
    temp = out.with_suffix(".partial")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(out)
    for name, value in report["waves"].items():
        print(name, value["segment"]["ndcg"], value["all"]["delta_ndcg"])


if __name__ == "__main__":
    main()
