"""Measure the paired change in full NDCG, using users as bootstrap clusters."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from .. import validation as val


def bootstrap(deltas, users, feeds, seed):
    # Unknown IDs denote anonymous sessions, so treat each of those feeds separately.
    clusters = np.where(users != 0, users, -1 - feeds.astype("i8"))
    _, ix = np.unique(clusters, return_inverse=True)
    count = np.bincount(ix)
    sums = np.bincount(ix, weights=deltas)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(40):
        sample = rng.integers(len(count), size=(50, len(count)))
        draws.extend(sums[sample].sum(1) / count[sample].sum(1))
    return np.quantile(draws, [.025, .975]).tolist()


def compare_files(raw, paths):
    labels = val.read_labels(raw)
    raw_files = sorted((raw / "val/impressions").glob("part-*.parquet"))
    feeds = pl.read_parquet(raw_files, columns=["feed_id", "user_id", "timestamp"]).sort("feed_id")
    metric = {}
    control, treatment = paths
    for arm, path in paths.items():
        scored = val.align(labels, pl.read_parquet(path))
        frame = val.per_feed(scored).select("feed_id", "ndcg").rename({"ndcg":arm})
        feeds = feeds.join(frame, on="feed_id", how="left", validate="1:1")
    baseline = pl.read_parquet(val.ARCHIVE, columns=["feed_id","issued_swa512"])
    feeds = feeds.join(baseline, on="feed_id", how="left", validate="1:1")
    ts = pl.col("timestamp")
    for i, (name, mask) in enumerate([("early", (ts > val.FIT_END) & (ts <= val.TUNE_END)),
                                       ("late", ts > val.TUNE_END)]):
        wave = feeds.filter(mask).sort("feed_id")
        if wave.height != val.EXPECTED[name][0] or wave.null_count().to_numpy().any():
            raise ValueError("Missing baseline, keys or predictions")
        score = {k: wave[k].to_numpy() for k in (treatment, control, "issued_swa512")}
        if not all(np.isfinite(s).all() for s in score.values()):
            raise ValueError("Non-finite feed metrics")
        d = score[treatment] - score[control]
        metric[name] = dict(feeds=len(d), ndcg={k:float(v.mean()) for k,v in score.items()},
                            paired_delta=float(d.mean()), paired_ci95=bootstrap(
                                d, wave["user_id"].to_numpy(), wave["feed_id"].to_numpy(), 260107+i),
                            improved_feeds=int((d>1e-12).sum()), degraded_feeds=int((d<-1e-12).sum()))
    return metric


def measure(raw, folder, milestone):
    return compare_files(raw, {arm: folder / f"{arm}-{milestone}-val.parquet" for arm in ("cosine", "aligned")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--milestone", type=int, required=True)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    results = measure(a.raw, a.folder, a.milestone)
    progress = json.loads((a.folder / "progress.json").read_text())
    result = dict(waves=results, training=progress["config"], milestone=a.milestone,
                  records=progress["records"][:a.milestone])
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(results), flush=True)
