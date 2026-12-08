"""Reconstruct before/after examples independently from original Parquet lists."""

import numpy as np
import polars as pl
from .stage import SRC, WORK, save
from ....sequential_transducer.stage import inventory


def main():
    a = np.load(WORK / "rows.npy")
    r = dict(np.load(SRC / "roster.npz"))
    offsets = np.r_[0, np.cumsum(r["size"], dtype="i8")]
    rng = np.random.default_rng(94601)
    sample = np.concatenate(
        [
            rng.choice(
                np.flatnonzero((a[:, 7] == t) & (a[:, 6] == m)), 16, replace=False
            )
            for t in (1, 2)
            for m in (0, 1)
        ]
    )
    files = inventory("train")
    cases = a[sample]
    doc = r["feed"][cases[:, 0]]
    source = r["part"][cases[:, 0]]
    lookup = {}
    for part in np.unique(source):
        group = doc[source == part]
        df = (
            pl.scan_parquet(files[part])
            .select("feed_id", "user_id", "target", "pos", "category_id", "item_id")
            .filter(pl.col("feed_id").is_in(pl.Series(group).implode()))
            .collect()
        )
        lookup.update({x["feed_id"]: x for x in df.iter_rows(named=True)})
    checked = 0
    for row, feed in zip(cases, doc):
        (
            j,
            hit,
            upper_slot,
            lower_slot,
            dist,
            same,
            multi,
            _,
            uid,
            upper_nearest,
            lower_nearest,
        ) = row
        item = lookup[feed]
        y = item["target"]
        p = item["pos"]
        c = item["category_id"]
        ii = item["item_id"]
        hit, upper_slot, lower_slot, upper_nearest, lower_nearest = (
            np.asarray([hit, upper_slot, lower_slot, upper_nearest, lower_nearest])
            - offsets[j]
        )
        assert uid == item["user_id"] and sum(y) == r["count"][j] and y[hit] == 1
        next_positive = min(
            (pp for pp, yy in zip(p, y) if yy == 1 and pp > p[hit]), default=np.inf
        )
        possibilities = [
            (i, k)
            for i in range(len(p))
            if p[i] < p[hit] and y[i] == 0
            for k in range(len(p))
            if y[k] == 0
            and p[k] - p[hit] == p[hit] - p[i]
            and c[k] == c[i]
            and ii[k] != ii[i]
            and (not multi or p[k] < next_positive)
        ]
        assert min(
            possibilities, key=lambda t: (c[t[0]] != c[hit], p[hit] - p[t[0]])
        ) == (upper_slot, lower_slot)
        assert min(possibilities, key=lambda t: p[hit] - p[t[0]]) == (
            upper_nearest,
            lower_nearest,
        )
        assert dist == p[hit] - p[upper_slot] and same == (c[hit] == c[upper_slot])
        checked += len(y)
    save(
        "audit",
        dict(
            original_parquet_shards=len(set(source)),
            checked_menus=len(cases),
            candidate_rows=checked,
            exact_choice_against_all_symmetric_pairs=True,
        ),
    )


if __name__ == "__main__":
    main()
