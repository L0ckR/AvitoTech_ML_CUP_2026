"""Read back sampled matched transitions from the raw donor histories and verify unpooled val scores."""

import json
import numpy as np
import polars as pl
from .data import HERE, WORK, FILES, H, ROSTER, CUT


def destinations(x, y):
    return x.astype("u8") * (1 << 32) + y.astype("u4")


def main():
    roster = pl.read_parquet(ROSTER / "roster.parquet").select(
        "feed_id", "user_id", "timestamp"
    )
    idxid = np.load(WORK / "idx-to-id.npy", mmap_mode="r")
    count = 0
    same = 0
    rng = np.random.default_rng(961371)
    max_cat = 0
    for j in rng.choice(512, 12, replace=False):
        z = (
            pl.read_parquet(FILES[j], columns=["feed_id", *H[:4]])
            .join(roster, on="feed_id")
            .filter(pl.col(H[0]).list.len() >= 2)
        )
        n = z[H[0]].list.len().to_numpy()
        seq = np.repeat(np.arange(len(n)), n)
        item, idx, cat, event = (z[k].explode().to_numpy() for k in H[:4])
        cos = z["timestamp"].to_numpy()
        usr = z["user_id"].to_numpy()
        ok = (seq[1:] == seq[:-1]) & (idx[1:] >= 0) & (idx[:-1] >= 0)
        pos = np.flatnonzero(ok)
        codes = destinations(idx[pos + 1], idx[pos])
        max_cat = max(max_cat, int(cat.max()))
        assert cat.max() < 64 and event.min() >= 0
        for phase in ["train", "hold"]:
            data = np.load(WORK / phase / f"{j:03}.npy", mmap_mode="r")
            pack = data[rng.choice(len(data), 32, replace=False)]
            en = destinations(pack[:, 0], pack[:, 1])
            en2 = destinations(pack[:, 2], pack[:, 3])
            found = {}
            for loc in np.flatnonzero(np.isin(codes, np.r_[en, en2])):
                a = pos[loc]
                role = seq[a]
                if (cos[role] > CUT) != (phase == "hold"):
                    continue
                if item[a + 1] != idxid[idx[a + 1]] or item[a] != idxid[idx[a]]:
                    raise ValueError("Exact item identity mismatch")
                found.setdefault(int(codes[loc]), []).append(
                    (usr[role], a, cat[a + 1], cat[a], event[a])
                )
            for row, x, y in zip(pack, en, en2):
                assert len(set(idxid[row[:4]])) == 4
                assert any(
                    (a[2:] == b[2:])
                    and (
                        (a[0] == b[0] and abs(a[1] - b[1]) >= 4)
                        if row[4]
                        else a[0] != b[0]
                    )
                    for a in found[int(x)]
                    for b in found[int(y)]
                )
                count += 1
                same += int(row[4])
    old = pl.read_parquet(WORK / "neural2/val-scores2.parquet")
    d = WORK / "events32-val"
    keys = pl.read_parquet(d / "keys.parquet")
    assert old.select("feed_id", "item_id", "target").equals(
        keys.select("feed_id", "item_id", "target").cast(
            old.select("feed_id", "item_id", "target").schema
        )
    )
    mask = np.load(d / "valid-bits.npy", mmap_mode="r")
    diffs = {}
    for arm in ["raw", "real", "sham"]:
        m = np.load(d / (arm + ".npy"), mmap_mode="r")
        greatest = 0.0
        for a in range(0, len(m), 30000):
            z = m[a : a + 30000, :16].astype("f4")
            b = (mask[a : a + 30000, None] >> np.arange(16, dtype="u4")) & 1
            assert (z[b == 0] == 0).all()
            maximum = np.where(b, z, -np.inf).max(axis=1)
            maximum = np.where(np.isfinite(maximum), maximum, 0.0)
            ref = old[arm + "_recent16"][a : a + 30000].to_numpy()
            greatest = max(greatest, float(np.max(np.abs(ref - maximum))))
        assert greatest < 0.0004
        diffs[arm] = greatest
    r = dict(
        source_quartets=count,
        same_buyer_verified=same,
        shards=12,
        maximum_sampled_category=max_cat,
        val_rows=len(old),
        maximum_recent16_delta_after_fp16_export=diffs,
    )
    (HERE / "audit.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r)


if __name__ == "__main__":
    main()
