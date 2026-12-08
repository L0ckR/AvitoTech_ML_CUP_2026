"""Evaluate the frozen long-feed blend against the incumbent and an equal-weight control."""
import json

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, per_feed_ndcg
from experiments.target_039.position_permutation.expand120 import evaluate as expanded
from . import tune


def evaluate_wave(early, numerator, full_rows, incumbent, scorer):
    rows, meta, ranks, wave = tune.load_wave(early, ("selected", "matched"))
    wave_rows = full_rows.filter(pl.col("tuning") == early)
    base_scores = incumbent[full_rows["tuning"].to_numpy() == early]
    mask = wave_rows["feed_id"].is_in(meta["feed_id"].implode()).to_numpy()
    if not wave_rows.filter(mask).select(*expanded.KEYS, "target").equals(rows.select(*expanded.KEYS, "target")):
        raise ValueError("Long feeds differ from the full wave's keys or targets")
    np.testing.assert_array_equal(base_scores[mask], ranks["incumbent"])
    expected = (2069, 639, 134212) if early else (4811, 1487, 306880)
    if (len(wave), len(meta), len(rows)) != expected:
        raise ValueError("Incomplete long-feed or full-wave coverage")

    scores = {"incumbent": base_scores}
    per = wave.select("feed_id", "user_cluster", "size", "incumbent").sort("feed_id")
    segment = per["size"].to_numpy() >= 120
    np.testing.assert_array_equal(per["feed_id"].filter(segment), meta["feed_id"])
    for arm in ("selected", "matched"):
        scores[arm] = base_scores.copy()
        scores[arm][mask] = tune.blend_rank(rows, ranks["incumbent"], ranks[arm], numerator)
        ids, values = per_feed_ndcg(wave_rows["feed_id"].to_numpy(), wave_rows["target"].to_numpy(), scores[arm])
        np.testing.assert_array_equal(ids, per["feed_id"].to_numpy())
        np.testing.assert_allclose(values[~segment], per["incumbent"].to_numpy()[~segment], atol=1e-14, rtol=0)
        per = per.with_columns(pl.Series(arm, values))

    all_feeds = expanded.deployed.score_wave(wave_rows, per, scores, np.ones(len(wave_rows), dtype=bool),
                                              np.ones(len(per), dtype=bool), scorer)
    long_feeds = expanded.deployed.score_wave(wave_rows, per, scores, mask, segment, scorer)
    all_feeds["delta_ndcg"] = {k: v["delta_ndcg"] for k, v in all_feeds["comparisons"].items()}
    for key, stats in long_feeds["comparisons"].items():
        other = all_feeds["comparisons"][key]
        np.testing.assert_allclose(other["delta_ndcg"], stats["delta_ndcg"] * len(meta) / len(wave),
                                   atol=1e-14, rtol=0)
        for count in ("improved_feeds", "degraded_feeds"):
            assert stats[count] == other[count]
    return per.with_columns(pl.lit("early" if early else "late").alias("wave")), {
        "all": all_feeds, "segment": long_feeds,
    }


def main():
    path = tune.HERE / "selection.json"
    selection_sha = digest(path)
    selection = json.loads(path.read_text())
    numerator = selection["numerator"]
    if (type(numerator) is not int or not 0 <= numerator <= tune.DENOMINATOR
            or selection["denominator"] != tune.DENOMINATOR or selection["source_sha256"] != digest(tune.__file__)
            or selection["input_manifest_sha256"] != digest(expanded.HERE / "results.json")):
        raise ValueError("Frozen weight, source or archived inputs have changed")
    full_rows, _, _, incumbent, _, _, _ = expanded.deployed.reference()
    scorer = expanded.old.official_scorer()
    early, early_report = evaluate_wave(True, numerator, full_rows, incumbent, scorer)
    np.testing.assert_allclose(early_report["segment"]["ndcg"]["selected"], selection["early_ndcg"],
                               atol=1e-12, rtol=0)
    late, late_report = evaluate_wave(False, numerator, full_rows, incumbent, scorer)
    if digest(path) != selection_sha:
        raise ValueError("Weight changed during evaluation")
    output = tune.HERE / "per_feed.parquet"
    stage = output.with_suffix(".partial")
    pl.concat([early, late]).sort("feed_id").write_parquet(stage, compression="zstd")
    stage.replace(output)
    report = {
        "selection_sha256": selection_sha, "numerator": numerator, "denominator": tune.DENOMINATOR,
        "official_scorer_sha256": expanded.old.METRIC_HASH, "per_feed_sha256": digest(output),
        "metric": "Full NDCG, arithmetic mean over complete feeds. All six scores per wave checked with the official scorer.",
        "waves": {"early": early_report, "late": late_report},
    }
    output = tune.HERE / "results.json"
    stage = output.with_suffix(".partial")
    stage.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    stage.replace(output)
    for name, wave in report["waves"].items():
        print(name, wave["segment"]["ndcg"], wave["all"]["delta_ndcg"])


if __name__ == "__main__":
    main()
