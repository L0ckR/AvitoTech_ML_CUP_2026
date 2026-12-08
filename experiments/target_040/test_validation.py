"""Run with python -m unittest experiments.target_040.test_validation.

Set AVITO_OFFICIAL_BASELINE_ZIP to the organizer's baseline.zip for the external check.
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import polars as pl

from experiments.target_040 import validation as val


class TestValidation(unittest.TestCase):
    def setUp(self):
        lengths = [37, 5, 2]
        feed = np.repeat([1, 2, 3], lengths)
        item = np.concatenate([np.arange(n) + 1 for n in lengths])
        self.labels = pl.DataFrame({"feed_id": feed, "item_id": item,
                                    "target": ((item % 4 == 0) & (feed != 2)).astype("i1"),
                                    "timestamp": np.repeat([val.FIT_END, val.TUNE_END, val.TUNE_END + 1], lengths)})
        self.scores = self.labels.select(val.KEYS).with_columns(pl.Series("score", (item % 3).astype("f4"))).reverse()
        self.joined = val.align(self.labels, self.scores)

    def test_macro_and_coverage(self):
        frame = val.per_feed(self.joined)
        result = val.summary(frame)
        self.assertEqual(result["groups"], 3)
        # Two zero-positive feeds receive 1. Their small sizes do not affect their weight.
        self.assertEqual(frame.filter(pl.col("feed_id") > 1)["ndcg"].to_list(), [1, 1])
        for k in val.METRICS:
            self.assertAlmostEqual(result[k], val.ranking_metrics(
                *[self.joined[c].to_numpy() for c in ["feed_id", "target", "score"]])[k], places=12)
        broken = self.scores.with_columns((pl.col("item_id") + 100).alias("item_id"))
        with self.assertRaises(ValueError):
            val.align(self.labels, broken)
        with self.assertRaises((ValueError, pl.exceptions.PolarsError)):
            val.align(self.labels, pl.concat([self.scores.slice(1), self.scores.slice(1, 1)]))
        with self.assertRaises(ValueError):
            val.align(self.labels, self.scores.with_columns(pl.lit(float("inf")).alias("score")))

        with TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.parquet"
            frame.select("feed_id", pl.col("rows").alias("M"), pl.col("positives").alias("K"),
                         (pl.col("feed_id") == 2).alias("early"), (pl.col("feed_id") == 3).alias("late"),
                         pl.col("ndcg").alias("mean512"),
                         pl.when(pl.col("feed_id") != 1).then(pl.col("ndcg")).alias("issued_swa512")).reverse().write_parquet(baseline)
            result = val.summary(val.add_baseline(frame, baseline))["paired"]
            self.assertEqual(result["mean512"]["groups"], 3)
            self.assertEqual(result["issued_swa512"]["groups"], 2)
            self.assertEqual(result["issued_swa512"]["delta_ndcg"], 0.0)

    @unittest.skipUnless(os.environ.get("AVITO_OFFICIAL_BASELINE_ZIP"), "provide the official ZIP for external comparison")
    def test_organizer_calculator(self):
        scorer, _ = val.organizer_scorer(os.environ["AVITO_OFFICIAL_BASELINE_ZIP"])
        official = scorer(self.joined.select("feed_id", "target", "score"))
        measured = val.summary(val.per_feed(self.joined))
        for k in val.METRICS:
            self.assertAlmostEqual(official[k], measured[k], places=12)


if __name__ == "__main__":
    unittest.main()
