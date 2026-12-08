"""Gather witnessed comparisons between neighboring same-category offers from earlier distinct shoppers."""

import json
from pathlib import Path
import numpy as np
import polars as pl
from ..exact_covisits.data import WORK as INDEX, SHARED, FILES
from ..episode_return.train import Codebook
from ..market.graph import RAW_TRAIN

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-anchored-rejections")


def main():
    WORK.mkdir(exist_ok=True)
    doc = pl.read_parquet(SHARED / "donors.parquet").sort("doc")
    queries = pl.read_parquet(SHARED / "query.parquet")
    assert doc["timestamp"].max() < queries["timestamp"].min() and not set(
        doc["user_id"]
    ).intersection(queries["user_id"])
    ids = doc["feed_id"].to_numpy()
    terms = np.load(INDEX / "terms.npy")
    lookup = np.full(1 + terms.max(), -1, "i4")
    lookup[terms] = np.arange(len(terms), dtype="i4")
    qr = np.memmap(INDEX / "query.bin", mode="r", dtype="i4").reshape(-1, 2)
    wanted = np.zeros(len(terms), bool)
    wanted[qr[:, 1][qr[:, 1] >= 0]] = 1
    assert np.array_equal(qr[:, 0], queries["q"])
    assert np.array_equal(terms[qr[:, 1]], queries["item_id"])
    queries["node"].to_numpy().astype("i4").tofile(WORK / "query-nodes.bin")
    book = Codebook(RAW_TRAIN)
    book.cache = np.load("/tmp/avito-balanced-topic-trials/sid.npy")
    rec = []
    totals = dict(
        donors=len(doc),
        source_cutoff=int(doc["timestamp"].max()),
        queries_start=int(queries["timestamp"].min()),
        comparisons_before_target_id_filter=0,
        candidate_rows=0,
        same_position_donors_removed=0,
    )
    for no, path in enumerate(FILES):
        x = pl.read_parquet(
            path,
            columns=[
                "feed_id",
                "item_id",
                "item_id__embedding_idx",
                "category_id",
                "target",
                "pos",
            ],
        )
        raw_ids = x["feed_id"].to_numpy()
        pos = np.searchsorted(ids, raw_ids)
        ok = ids[pos.clip(max=len(ids) - 1)] == raw_ids
        x = x.with_columns(pl.Series("doc", pos.astype("i4"))).filter(pl.Series(ok))
        unique = x["pos"].list.n_unique() == x["pos"].list.len()
        totals["same_position_donors_removed"] += int((~unique).sum())
        x = x.filter(unique)
        n = x["pos"].list.len().to_numpy().astype("i4")
        a = np.r_[0, np.cumsum(n)[:-1]]
        q = np.repeat(np.arange(len(x), dtype="i4"), n)
        iid, ix, c, y, p = [
            x[k].explode().to_numpy()
            for k in [
                "item_id",
                "item_id__embedding_idx",
                "category_id",
                "target",
                "pos",
            ]
        ]
        last = np.maximum.reduceat(np.where(y > 0, p, -1), a)
        grid = np.full((len(x), 300), -1, "i4")
        grid[q, p] = np.arange(len(q), dtype="i4")
        plus = np.flatnonzero((y > 0) & (iid > 0) & (c > 0))
        deltas = np.r_[-5:0, 1:6].astype("i4")
        # Use exact observed positions, allowing for gaps. Both options must precede the last real response.
        target = p[plus, None] + deltas
        opp = grid[q[plus, None], target.clip(0, 299)]
        yes = (
            (target >= 0)
            & (target < 300)
            & (target <= last[q[plus, None]])
            & (opp >= 0)
            & (y[opp] == 0)
            & (iid[opp] > 0)
            & (iid[opp] != iid[plus, None])
            & (c[opp] == c[plus, None])
        )
        idx, col = np.where(yes)
        ll = plus[idx]
        rr = opp[idx, col]
        totals["comparisons_before_target_id_filter"] += len(ll)
        left = np.r_[ll, rr]
        right = np.r_[rr, ll]
        target_id = iid[left]
        t = lookup[target_id.clip(max=len(lookup) - 1)]
        use = (target_id < len(lookup)) & (t >= 0) & wanted[t.clip(0)]
        left, right, t = left[use], right[use], t[use]
        if len(left):
            # One comparison per historical buyer/current listing. Nearest observed rival, then smaller ID.
            order = np.lexsort((iid[right], abs(p[left] - p[right]), t, q[left]))
            qq = q[left[order]]
            tt = t[order]
            ord1 = order[np.r_[True, (qq[1:] != qq[:-1]) | (tt[1:] != tt[:-1])]]
            left, right, t = left[ord1], right[ord1], t[ord1]
            ri = iid[right]
            rc = np.where(ri < len(lookup), lookup[ri.clip(max=len(lookup) - 1)], -1)
            node = book.nodes(ix[right], c[right])
            band = np.digitize(p[left], [2, 5, 12, 24, 48, 96, 180]) + 8 * (
                p[left] > p[right]
            )
            rec.append(
                np.column_stack(
                    (t, x["doc"].to_numpy()[q[left]], rc, node, band, y[left])
                ).astype("i4")
            )
            totals["candidate_rows"] += len(left)
        if (no + 1) % 128 == 0:
            print(no + 1, totals, flush=True)
    data = np.concatenate(rec)
    # Matched-label control preserves positives of the identical item, original position band, and side of the rival.
    sort = np.lexsort((data[:, 1], data[:, 4], data[:, 0]))
    data = data[sort]
    cells = data[:, 0].astype("i8") * 16 + data[:, 4]
    start = np.r_[0, 1 + np.flatnonzero(np.diff(cells))]
    sz = np.diff(np.r_[start, len(data)])
    idx = np.arange(len(data)) - np.repeat(start, sz)
    rng = np.random.default_rng(217101)
    rotation = 1 + (rng.random(len(sz)) * np.maximum(sz - 1, 1)).astype("i4")
    lab = data[:, 5]
    rolled = lab[
        np.repeat(start, sz) + (idx + np.repeat(rotation, sz)) % np.repeat(sz, sz)
    ]
    band = data[:, 4]
    rate = np.bincount(band, weights=lab, minlength=16) / np.bincount(
        band, minlength=16
    ).clip(1)
    expected = (np.add.reduceat(lab, start) + 5 * rate[band[start]]) / (sz + 5)
    data[:, 4] = (1e6 * np.repeat(expected, sz)).round().astype("i4")
    data[:, 5] = lab + 2 * rolled
    data.tofile(WORK / "source.bin")
    totals.update(
        covered_previous_buyers=int(len(np.unique(data[:, 1]))),
        positives=int(((data[:, 5] & 1) > 0).sum()),
        sham_changed=int((((data[:, 5] & 1) > 0) != (data[:, 5] >= 2)).sum()),
        strata=len(sz),
    )
    (HERE / "bank.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(totals, flush=True)


if __name__ == "__main__":
    main()
