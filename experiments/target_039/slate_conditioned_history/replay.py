"""Recompute the held-out rank metrics from saved scores and official labels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import ranking_metrics


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work", type=Path, help="Output directory from measure.py")
work = parser.parse_args().work
report = json.loads((work / "results.json").read_text())
raw = Path("/tmp/avito-model-plan/real_val/impressions")
key = ["feed_id", "item_id", "target"]
official = (
    pl.scan_parquet(sorted(raw.glob("*.parquet")))
    .filter(pl.col("timestamp") > 1790110848)
    .select("feed_id", "timestamp", "item_id", "target")
    .explode("item_id", "target")
    .sort(key[:2])
    .collect()
)
feed, item, y, t = (official[name].to_numpy() for name in (*key, "timestamp"))
expected = official.select(key).with_columns(pl.col(key).cast(pl.Int64))
assert len(official) == 662210
pos = np.arange(len(feed))
starts = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
sizes = np.diff(np.r_[starts, len(feed)])
unique_points = np.repeat(sizes + starts, sizes) - pos


def canonicalize(score):
    index = np.lexsort((item, -score, feed))
    points = np.empty(len(feed), dtype=np.int64)
    points[index] = unique_points
    return points


def rank_frame(path):
    frame = pl.read_parquet(path).sort(key[:2])
    assert frame.select(key).with_columns(pl.col(key).cast(pl.Int64)).equals(expected)
    return canonicalize(frame["score"].to_numpy())


r02 = rank_frame(Path("solution/history-neural-fulltrain-r02/ensemble-validation.parquet"))
policy_active = np.repeat((sizes >= 51) & (sizes <= 119), sizes)
sid = pl.read_parquet("solution/sid-next-item-20261118/per_feed.parquet").sort("feed_id")
np.testing.assert_array_equal(sid["feed_id"].to_numpy(), feed[starts])
sid_scores = sid["deployment_behavioral"].to_numpy()
for arm in ("standard", "slate"):
    model = {}
    for seed in (666, 42):
        path = work / f"{arm}_{seed}.parquet"
        expected_sha = report["seeds"][str(seed)]["training"][arm]["predictions_sha256"]
        assert sha256(path.read_bytes()).hexdigest() == expected_sha
        model[f"{arm}_{seed}"] = rank_frame(path)
    model[arm] = canonicalize(sum(model.values()))
    for name, score in model.items():
        for split, mask in (("early", t <= 1790233728), ("late", t > 1790233728)):
            observed = ranking_metrics(feed[mask], y[mask], score[mask])["ndcg"]
            np.testing.assert_allclose(observed, report["splits"][split]["ndcg"][name], atol=1e-12, rtol=0)
            combined = canonicalize(3 * r02 + score)
            observed = ranking_metrics(feed[mask], y[mask], combined[mask])["ndcg"]
            np.testing.assert_allclose(observed, report["splits"][split]["ndcg"]["blend_" + name], atol=1e-12, rtol=0)
            active_mask = mask & policy_active
            inactive_mask = mask & ~policy_active
            inactive = ranking_metrics(feed[inactive_mask], y[inactive_mask], combined[inactive_mask])
            observed = (sid_scores[active_mask[starts]].sum() + inactive["groups"] * inactive["ndcg"]) / mask[starts].sum()
            np.testing.assert_allclose(observed, report["splits"][split]["ndcg"]["preserve_sid_" + name], atol=1e-12, rtol=0)
print("Matched 662210 independent official validation keys and metrics for both waves, both arms and the rank blends.")
