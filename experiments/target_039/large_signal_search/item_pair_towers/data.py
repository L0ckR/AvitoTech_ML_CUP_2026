"""Match real neighboring item transitions against competing transitions while retaining item identity."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from ..conditional_audience.data import WORK as ROSTER
from ..shared_assortment.stage import FILES
from ..market.graph import RAW_TRAIN, embeddings

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-item-pair-towers")
H = [
    "history__item_id",
    "history__item_id__embedding_idx",
    "history__category_id",
    "history__event_type",
    "history__event_source",
]
CUT = 1789618944


def assemble(path, roster, counts, j):
    z = (
        pl.read_parquet(path, columns=["feed_id", *H])
        .join(roster, on="feed_id", how="inner")
        .filter(pl.col(H[0]).list.len() >= 2)
    )
    nn = z[H[0]].list.len().to_numpy().astype("i4")
    st = np.r_[0, np.cumsum(nn)]
    if len(nn) == 0:
        return
    q = np.repeat(np.arange(len(z)), nn)
    item, ix, cat, act, src = [z[k].explode().to_numpy() for k in H]
    # The sequence is newest first. anchor at pos+1, destination at pos.
    pos = np.flatnonzero(
        (q[1:] == q[:-1])
        & (item[1:] > 0)
        & (item[:-1] > 0)
        & (item[1:] != item[:-1])
        & (ix[1:] >= 0)
        & (ix[:-1] >= 0)
        & (ix[1:] != ix[:-1])
        & (cat[1:] >= 0)
        & (cat[:-1] >= 0)
    )
    q = q[pos]
    a, b = ix[pos + 1], ix[pos]
    ai, bi = item[pos + 1], item[pos]
    ca, cb = cat[pos + 1].astype("i4"), cat[pos].astype("i4")
    split = (z["timestamp"].to_numpy()[q] > CUT).astype("i4")
    # Same two categories and same type of the destination event in both assignments.
    types = (ca * 64 + cb) * 128 + act[pos].astype("i4")
    coarse = split * 64 * 64 * 128 + types
    owned = coarse.astype("i8") * len(z) + q
    rg = np.random.default_rng(83217 + j)
    rows = np.arange(len(pos))
    available = np.ones(len(rows), bool)
    result = [[], []]
    stats = dict(
        events=len(item),
        adjacent_occurrences=int(np.sum(nn - 1)),
        valid_pairs=len(rows),
        buyers=len(z),
        within_matches=[0, 0],
        cross_matches=[0, 0],
    )
    # First assign rivals from the same purchaser's real alternatives. For the remainder
    # find a different purchaser observed within the same source shard and time partition.
    for same, group in [(True, owned), (False, coarse)]:
        left = rows[available]
        # Randomize within matching block before pairing disjoint pairs of real transitions.
        order = left[np.lexsort((rg.random(len(left)), group[left]))]
        if len(order) == 0:
            continue
        g = group[order]
        starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(g)])
        rel = np.arange(len(g)) - np.repeat(starts, sizes)
        ix0 = np.flatnonzero((rel % 2 == 0) & (rel + 1 < np.repeat(sizes, sizes)))
        u, v = order[ix0], order[ix0 + 1]
        keep = (
            (ai[u] != ai[v])
            & (ai[u] != bi[v])
            & (bi[u] != ai[v])
            & (bi[u] != bi[v])
            & (a[u] != a[v])
            & (a[u] != b[v])
            & (b[u] != a[v])
            & (b[u] != b[v])
        )
        if same:
            keep &= np.abs(pos[u] - pos[v]) >= 4
        else:
            keep &= q[u] != q[v]
        u, v = u[keep], v[keep]
        assert np.array_equal(split[u], split[v])
        available[u] = False
        available[v] = False
        for fold in range(2):
            sel = split[u] == fold
            lu, lv = u[sel], v[sel]
            info = stats["within_matches"] if same else stats["cross_matches"]
            info[fold] += len(lu)
            # four dense vector lookup indices, strict same-buyer marker.
            vals = np.column_stack(
                (a[lu], b[lu], a[lv], b[lv], np.full(len(lu), int(same), "i4"))
            ).astype("i4")
            result[fold].append(vals)
    for part, items in enumerate(result):
        arr = np.concatenate(items) if items else np.empty((0, 5), "i4")
        # Physical order independent of same-buyer matching order.
        rg.shuffle(arr)
        name = "train" if part == 0 else "hold"
        (WORK / name).mkdir(exist_ok=True)
        np.save(WORK / name / f"{j:03}.npy", arr)
    counts.append(stats)
    return stats


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--shards", type=int, default=512)
    args = cli.parse_args()
    WORK.mkdir(exist_ok=True)
    roster = pl.read_parquet(ROSTER / "roster.parquet").select(
        "feed_id", "user_id", "timestamp"
    )
    assert roster["user_id"].n_unique() == len(roster) and len(FILES) == 512
    labels = ["train", "hold"]
    sums = []
    for j, path in enumerate(FILES[: args.shards]):
        info = WORK / f"shards/{j:03}.json"
        if info.exists():
            sums.append(json.loads(info.read_text()))
        else:
            s = assemble(path, roster, sums, j)
            info.parent.mkdir(exist_ok=True)
            info.write_text(json.dumps(s) + "\n")
        if j % 32 == 31:
            a = {
                k: np.array([d[k] for d in sums]).sum(axis=0).tolist() for k in sums[0]
            }
            print(j + 1, a, flush=True)
    a = {k: np.array([d[k] for d in sums]).sum(axis=0).tolist() for k in sums[0]}
    a.update(
        split_order=labels,
        source_shards=len(sums),
        cutoff=CUT,
        embedding_rows=len(embeddings(RAW_TRAIN)),
    )
    (HERE / "inventory.json").write_text(json.dumps(a, indent=2) + "\n")


if __name__ == "__main__":
    main()
