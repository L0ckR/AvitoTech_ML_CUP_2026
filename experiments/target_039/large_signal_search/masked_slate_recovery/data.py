"""Construct disjoint visible and hidden subsets before sampling any training targets."""

from pathlib import Path
import json
import numpy as np
import polars as pl
from ..item_pair_towers.data import FILES, ROSTER, RAW_TRAIN, CUT as CUT
from ..market.graph import embeddings, RAW_VAL as RAW_VAL

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-masked-slate-recovery")
C = ["item_id", "item_id__embedding_idx", "category_id", "target", "pos"]
H = ["history__item_id__embedding_idx", "history__category_id", "history__event_type"]
NX, NH, NM, NQ = 24, 24, 12, 16
DIM = NX + NH + NM + NQ


def pack_indices(rows, groups, width, total):
    out = np.full((total, width), -1, "i4")
    if len(rows):
        group = groups[rows]
        start = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
        ranks = np.arange(len(rows)) - np.repeat(
            start, np.diff(np.r_[start, len(rows)])
        )
        use = ranks < width
        out[group[use], ranks[use]] = rows[use]
    return out


def take(a, inds, default):
    return np.where(inds >= 0, a[inds.clip(0)], default)


def open_array(name, shape, dtype):
    return np.lib.format.open_memmap(
        WORK / (name + ".npy"), mode="w+", dtype=dtype, shape=shape
    )


def stage():
    WORK.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261120)
    raw = embeddings(RAW_TRAIN)
    ro = (
        pl.read_parquet(ROSTER / "roster.parquet")
        .filter((pl.col("user_id").hash(seed=20261120) % 4) == 0)
        .sort("feed_id")
    )
    assert len(ro) == ro["user_id"].n_unique() == ro["feed_id"].n_unique()
    n = len(ro)
    feed_filter = ro["feed_id"].implode()
    keys = ro["feed_id"].to_numpy()
    ro.write_parquet(WORK / "source.parquet")
    vec = open_array("source-v", (n, DIM, 128), "i1")
    cat = open_array("source-cat", (n, DIM), "i1")
    idx = open_array("source-idx", (n, DIM), "i4")
    aux = open_array("source-aux", (n, NQ + NH + 1), "i2")
    user = open_array("source-u", (n, 128), "i1")
    marked = np.zeros(n, "?")
    counts = np.zeros(5, "i8")
    for j, path in enumerate(FILES):
        d = (
            pl.scan_parquet(path)
            .filter(pl.col("feed_id").is_in(feed_filter))
            .select(
                "feed_id", "user_embedding", *C, *(pl.col(k).list.head(NH) for k in H)
            )
            .collect()
        )
        if not len(d):
            continue
        ix = np.searchsorted(keys, d["feed_id"].to_numpy())
        assert not marked[ix].any()
        marked[ix] = 1
        d = d.with_row_index("g")
        m = len(d)
        flat = d.select("g", *C).explode(C)
        valid = (flat["item_id"] > 0).to_numpy()
        dup = flat.select("g", "item_id").is_duplicated().to_numpy()
        if dup.any():
            flat = (
                flat.filter(pl.Series(valid))
                .sort("g", "pos")
                .unique(["g", "item_id"], maintain_order=True)
            )
        else:
            flat = flat.filter(pl.Series(valid))
        g, ci, cc, y, pos = [flat[k].to_numpy() for k in ("g", *C[1:])]
        order = np.lexsort((rng.random(len(g)), g))
        gs = g[order]
        sizes = np.bincount(gs, minlength=m)
        offset = np.r_[0, sizes.cumsum()]
        rank = np.arange(len(gs)) - offset[gs]
        prior = 2 * rank < sizes[gs]
        vr = order[prior]
        hr = order[~prior]
        vis = pack_indices(vr, g, NX, m)
        masked = pack_indices(hr, g, NM, m)
        posi = pack_indices(hr[y[hr] > 0], g, 1, m)
        nega = pack_indices(hr[y[hr] == 0], g, NQ - 1, m)
        q = np.column_stack((posi, nega))
        cids = np.column_stack((vis, masked, q))
        cindex = take(ci, cids, -1)
        ccat = take(cc, cids, -2)
        h = d.select("g", *H).explode(H).filter(pl.col(H[0]).is_not_null())
        hg = h["g"].to_numpy()
        hi = pack_indices(np.arange(len(h)), hg, NH, m)
        hindex = take(h[H[0]].to_numpy(), hi, -1)
        hcat = take(h[H[1]].to_numpy(), hi, -2)
        item = np.column_stack((cindex[:, :NX], hindex, cindex[:, NX:]))
        cats = np.column_stack((ccat[:, :NX], hcat, ccat[:, NX:]))
        # -2 is padding; -1 identifies an existing observation with an unknown category.
        order_out = np.argsort(ix)
        ds = ix[order_out]
        lookup = item[order_out]
        data = raw[lookup.clip(0)]
        data[lookup < 0] = 0
        vec[ds] = data
        cat[ds] = cats[order_out]
        idx[ds] = lookup
        aux[ds] = np.column_stack(
            (
                take(pos, q, -1),
                take(h[H[2]].to_numpy(), hi, -1),
                d["item_id"].list.len().to_numpy(),
            )
        )[order_out]
        user[ds] = d["user_embedding"].explode().to_numpy().reshape(-1, 128)[order_out]
        counts += [
            len(d),
            len(flat),
            int((masked >= 0).sum()),
            int(((q[:, 0] >= 0) & (q[:, 1] >= 0)).sum()),
            int(dup.sum()),
        ]
        if j % 64 == 63:
            print("staged", j + 1, counts, flush=True)
    assert marked.all()
    result = dict(
        feeds=int(counts[0]),
        unique_candidates=int(counts[1]),
        masked_targets=int(counts[2]),
        supervised_choices=int(counts[3]),
        duplicated_source_rows=int(counts[4]),
        shards=len(FILES),
        max_timestamp=int(ro["timestamp"].max()),
    )
    (HERE / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    stage()
