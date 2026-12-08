"""Regression tests for repeated training items without weakening score keys."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neural_data import FeedData


class OccurrenceAlignment(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "impressions").mkdir()
        (self.root / "item_embeddings").mkdir()
        table = np.arange(4 * 128, dtype=np.int16).reshape(4, 128).astype(np.int8)
        table.tofile(self.root / "item_embeddings/data.memmap")
        (self.root / "item_embeddings/data.meta").write_text(json.dumps({"dtype": "int8", "shape": [4, 128]}))
        self.raw = pl.DataFrame({"feed_id": [101], "timestamp": [1789900000], "user_id": [9],
            "item_id": [[7, 7, 8]], "category_id": [[1, 1, 2]], "item_id__embedding_idx": [[1, 1, 2]],
            "pos": [[4, 1, 1]], "target": [[0, 1, 0]], "user_embedding": [[1] * 128],
            **{f"f{i}": [[10., 20., 30.]] for i in range(1, 6)},
            "history__item_id__embedding_idx": [[-1, 2, 2]], "history__category_id": [[1, 2, 2]],
            "history__event_type": [[1, 2, 2]], "history__event_source": [[0, 1, 1]]})
        self.path = self.root / "impressions/part.parquet"
        self.raw.write_parquet(self.path)
        self.features = pl.DataFrame({"feed_id": [101, 101, 101], "item_id": [8, 7, 7],
                                      "pos": [1, 1, 4], "f1": [30., 20., 10.], "custom": [300., 200., 100.]})

    def test_repeated_item_and_repeated_position_preserve_occurrences(self):
        data = FeedData(self.root, features=self.features, feature_names=["f1", "custom"])
        self.assertEqual(data.keys["item_id"].to_list(), [7, 7, 8])
        self.assertEqual(data.features.tolist(), [[10., 100.], [20., 200.], [30., 300.]])
        self.assertEqual(data.targets.tolist(), [0., 1., 0.])
        self.assertEqual(data.positions.tolist(), [4, 1, 1])
        self.assertEqual(data.offsets.tolist(), [0, 3])
        self.assertNotIn("pos", data.feature_names)
        self.assertTrue(torch.equal(data.items[0], data.items[1]))

    def test_raw_only_features_preserve_occurrences(self):
        data = FeedData(self.root)
        self.assertEqual(data.features[:, data.feature_names.index("f1")].tolist(), [10., 20., 30.])
        self.assertNotIn("pos", data.feature_names)

    def test_ambiguous_or_missing_position_rejected(self):
        with self.assertRaises(ValueError):
            FeedData(self.root, features=self.features.drop("pos"))
        with self.assertRaises(pl.exceptions.ComputeError):
            FeedData(self.root, features=pl.concat([self.features, self.features.head(1)]))
        wrong_position = self.features.with_columns(pl.when(pl.col("custom") == 200).then(9).otherwise(pl.col("pos")).alias("pos"))
        with self.assertRaises(ValueError):
            FeedData(self.root, features=wrong_position)

    def test_validation_and_test_still_require_unique_pair_keys(self):
        for labeled in (True, False):
            self.raw.drop("pos", *([] if labeled else ["target"])).write_parquet(self.path)
            with self.assertRaises(pl.exceptions.ComputeError):
                FeedData(self.root, features=self.features.drop("pos"))


if __name__ == "__main__":
    unittest.main()
