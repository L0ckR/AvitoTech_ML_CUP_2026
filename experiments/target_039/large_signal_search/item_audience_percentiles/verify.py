"""Reconstruct a stratified sample of exact item cohorts independently from its donor parquet rows."""

import numpy as np
import polars as pl
from .bank import HERE, WORK, WIT, VAL, FIELDS, KEEP, FILES, ASSORT, write


def mix(value):
    value = (value ^ (value >> 16)) * 0x7FEB352D & 0xFFFFFFFF
    value = (value ^ (value >> 15)) * 0x846CA68B & 0xFFFFFFFF
    return value ^ (value >> 16)


def main():
    items = pl.read_parquet(WORK / "query.parquet")["item_id"].to_numpy()
    d = pl.read_parquet(
        WIT / "val/rows.parquet", columns=["item_id", "target", "timestamp", *FIELDS]
    )
    n = np.load(WORK / "counts.npy")
    source = np.load(WORK / "val-true.npy", mmap_mode="r")
    rng = np.random.default_rng(92933)
    ii = d["item_id"].to_numpy()
    slot = np.searchsorted(items, ii).clip(0, len(items) - 1)
    eligible = (
        (items[slot] == ii)
        & (n[slot] >= 4)
        & (n[slot] < 100)
        & np.isfinite(source).all(1)
    )
    rows = np.r_[
        *[
            rng.choice(
                np.flatnonzero(eligible & (d["target"].to_numpy() == y)),
                20,
                replace=False,
            )
            for y in (0, 1)
        ]
    ]
    tested = np.unique(ii[rows])
    don = pl.read_parquet(ASSORT / "donors.parquet", columns=["feed_id", "user_id"])
    pu = pl.read_parquet(WIT / "production/roster.parquet", columns=["user_id"])
    vu = pl.scan_parquet(str(VAL / "*.parquet")).select("user_id").collect()
    donors = don.filter(
        ~pl.col("user_id").is_in(pl.concat([pu, vu])["user_id"].unique().implode())
    )
    cols = ["item_id", *FIELDS]
    collected = []
    selected = donors["feed_id"].to_numpy()
    maxid = int(selected.max())
    lookup = np.zeros(maxid + 1, bool)
    lookup[selected] = True
    for part in FILES:
        # Scan only feed and item IDs for most rows. Request features only for a feed with a tested ID.
        q = pl.read_parquet(part, columns=["feed_id", "item_id"])
        ids = q["feed_id"].to_numpy()
        good = np.zeros(len(q), bool)
        within = (ids >= 0) & (ids <= maxid)
        good[within] = lookup[ids[within]]
        hit = q.filter(pl.Series(good)).filter(
            pl.col("item_id").list.eval(pl.element().is_in(tested)).list.any()
        )["feed_id"]
        if len(hit) == 0:
            continue
        x = (
            pl.scan_parquet(part)
            .filter(pl.col("feed_id").is_in(hit.implode()))
            .select("feed_id", "timestamp", *cols)
            .explode(*cols)
            .filter(pl.col("item_id").is_in(tested))
            .unique(["feed_id", "item_id"], keep="first", maintain_order=True)
            .collect()
        )
        collected.append(x)
    data = pl.concat(collected)
    obs = np.load(WORK / "obs.npy", mmap_mode="r")
    time = np.load(WORK / "time.npy", mmap_mode="r")
    err = 0.0
    audited = 0
    for q in rows:
        j = slot[q]
        prev = data.filter(pl.col("item_id") == int(items[j]))
        assert len(prev) == n[j]
        ix = sorted(
            range(len(prev)), key=lambda k: mix(int(prev["feed_id"][k]) ^ mix(int(j)))
        )[:KEEP]
        previous = prev[ix]
        h = previous.select(FIELDS).to_numpy().astype(float)
        dh = previous["timestamp"].to_numpy()
        a = np.column_stack((dh, h))
        b = np.column_stack((time[j, : len(h)], obs[j, : len(h)]))
        np.testing.assert_array_equal(a[np.lexsort(a.T)], b[np.lexsort(b.T)])
        now = d["timestamp"][int(q)]
        curr = d[int(q)].select(FIELDS).to_numpy().ravel().astype(float)
        expected = []
        for col in [0, 2, 4]:
            valid = np.isfinite(h[:, col])
            v = h[valid, col]
            hh = h[valid]
            ref = 1 if col == 2 else 2
            w = np.exp(
                -np.log(2.0) * (int(now) - dh[valid]) / 86400.0 / 4.0
                - np.nan_to_num(np.abs(curr[ref] - hh[:, ref]), nan=0.2) / 0.15
            )
            cmp = (curr[col] > v) + 0.5 * (curr[col] == v)
            expected.extend(
                [
                    (cmp.sum() + 0.5) / (len(v) + 1) - 0.5,
                    np.average(cmp, weights=w) - 0.5,
                    (curr[col] - v.mean()) / (v.std() + 0.09),
                    curr[col] - np.average(v, weights=w),
                ]
            )
        dd = h[:, 0] - h[:, 2]
        v = curr[0] - curr[2]
        cmp = (v > dd) + 0.5 * (v == dd)
        expected.extend([(cmp.sum() + 0.5) / (len(dd) + 1) - 0.5, v - dd.mean()])
        error = np.abs(np.asarray(expected) - source[q])
        err = max(err, float(error.max()))
        audited += len(prev)
        np.testing.assert_allclose(source[q], expected, atol=2e-6, rtol=0)
    write(
        HERE / "verified.json",
        dict(
            candidate_rows=len(rows),
            exact_items=len(tested),
            raw_audience_observations=audited,
            donor_shards=len(FILES),
            max_absolute_feature_error=err,
        ),
    )
    print(audited, err, flush=True)


if __name__ == "__main__":
    main()
