"""Quantify logged response by position independently of the selection model and r02."""

import numpy as np
import polars as pl
from .data import HERE, ROSTER, ARMS, digest, write
from ..choice_expert.evaluate import components
from ..shared_assortment.stage import FILES


def main():
    r = (
        pl.read_parquet(ROSTER)
        .select("feed_id", "arm", "pair_id", "shard", "size", "positives")
        .sort("pair_id", "arm")
    )
    ids = r["feed_id"].implode()
    parts = []
    for j in r["shard"].unique():
        path = next(p for p in FILES if int(str(p).split("/")[-1].split("-")[1]) == j)
        raw = (
            pl.scan_parquet(path)
            .filter(pl.col("feed_id").is_in(ids))
            .select("feed_id", "item_id", "pos", "target")
            .collect()
        )
        parts.append(
            raw.explode("item_id", "pos", "target").sort("feed_id", "pos", "item_id")
        )
    z = pl.concat(parts).sort("feed_id", "pos", "item_id")
    f, pos, y = [z[k].to_numpy() for k in ["feed_id", "pos", "target"]]
    st, n = components(f)
    p = np.add.reduceat(y.astype("i4"), st)
    assert (p > 0).all()
    q = r.sort("feed_id")
    np.testing.assert_array_equal(f[st], q["feed_id"].to_numpy())
    np.testing.assert_array_equal(n, q["size"].to_numpy())
    np.testing.assert_array_equal(p, q["positives"].to_numpy())
    rank = np.arange(len(z)) - np.repeat(st, n) + 1
    disc = 1 / np.log2(1 + rank)
    idcg = np.r_[0.0, np.cumsum(1 / np.log2(np.arange(2, n.max() + 2)))][p]
    actual = np.add.reduceat(y * disc, st) / idcg
    uniform = p / n * np.add.reduceat(disc, st) / idcg
    median = np.add.reduceat((rank / n.repeat(n)) * y, st) / p
    head = np.add.reduceat((rank <= 10) * y, st) / p
    tail = np.add.reduceat((rank == np.repeat(n, n)) * y, st) / p
    gen = {}
    for arm in ARMS:
        keep = q["arm"].to_numpy() == arm
        metrics = {}
        for label, band in [
            ("all", n > 0),
            ("short", n <= 50),
            ("mid", (n > 50) & (n < 120)),
            ("long", n >= 120),
        ]:
            use = keep & band
            metrics[label] = dict(
                feeds=int(use.sum()),
                logged_order_ndcg=float(actual[use].mean()),
                uniform_order_expected=float(uniform[use].mean()),
                observed_excess=float(np.mean(actual[use] - uniform[use])),
                positive_fractional_rank=float(median[use].mean()),
                per_feed_share_of_positives_in_first10=float(head[use].mean()),
                per_feed_share_of_positives_in_last_slot=float(tail[use].mean()),
                feeds_with_any_logged_top10_positive=int((head[use] > 0).sum()),
            )
        gen[arm] = metrics
    out = dict(roster_sha256=digest(ROSTER), rows=len(z), feeds=len(st), metrics=gen)
    write(HERE / "source-audit.json", out)
    print({k: v["all"] for k, v in gen.items()}, flush=True)


if __name__ == "__main__":
    main()
