"""Reconstruct a random sample of packed comparisons from the raw production lists."""

import json
import numpy as np
import polars as pl
from .stage import HERE, WORK, INDEX, SHARED, FILES, Codebook, RAW_TRAIN


def main():
    arr = np.memmap(WORK / "source.bin", dtype="i4", mode="r").reshape(-1, 6)
    pick = np.random.default_rng(73672).choice(len(arr), 256, replace=False)
    rows = arr[pick]
    donors = pl.read_parquet(SHARED / "donors.parquet").sort("doc")
    feed = donors["feed_id"].to_numpy()[rows[:, 1]]
    keys = pl.Series("feed_id", feed).unique()
    allrows = (
        pl.scan_parquet(FILES)
        .filter(pl.col("feed_id").is_in(keys.implode()))
        .select(
            "feed_id",
            "item_id",
            "item_id__embedding_idx",
            "category_id",
            "pos",
            "target",
        )
        .collect()
    )
    raw = {r["feed_id"]: r for r in allrows.iter_rows(named=True)}
    book = Codebook(RAW_TRAIN)
    terms = np.load(INDEX / "terms.npy")
    strict = 0
    for (term, doc, rival, node, expected, lab), key in zip(rows, feed):
        rr = raw[key]
        ii, ix, c, p, y = [
            np.asarray(rr[k])
            for k in [
                "item_id",
                "item_id__embedding_idx",
                "category_id",
                "pos",
                "target",
            ]
        ]
        ids = np.flatnonzero(ii == terms[term])
        assert len(ids) >= 1
        opts = []
        for l in ids:
            ok = (
                (p <= p[y > 0].max())
                & (p[l] <= p[y > 0].max())
                & (ii > 0)
                & (ii != ii[l])
                & (y == 1 - y[l])
                & (c == c[l])
                & (abs(p - p[l]) >= 1)
                & (abs(p - p[l]) <= 5)
            )
            for j in np.flatnonzero(ok):
                opts.append((abs(p[j] - p[l]), ii[j], l, j))
        assert opts
        _, _, l, j = min(opts)
        assert y[l] == (lab & 1) and 0 <= expected <= 1000000
        if rival >= 0:
            assert ii[j] == terms[rival]
            strict += 1
        assert node == book.nodes(ix[j : j + 1], c[j : j + 1])[0]
    d = dict(
        rows_checked=len(rows),
        distinct_raw_source_feeds=len(raw),
        rival_term_id_checked=strict,
        item_outcome_competitor_position_category_and_sid="all matched",
    )
    (HERE / "raw-audit.json").write_text(json.dumps(d, indent=2) + "\n")
    print(d)


if __name__ == "__main__":
    main()
