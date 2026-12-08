"""Compute exact global history counts on the buyer-disjoint 64k donor bank."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.data.flatten import feed_layout, read_feeds, read_flat
from avito_ranker.features import covisitation
from ..dec04_bounded_features.covis import NAMES, score
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_history_tree.features import manual
from .panel import OUT, arms


def run():
    if (OUT / "features.json").exists():
        return
    panel = json.loads((OUT / "panel.json").read_text())
    donors = np.load(OUT / "donors-fidx.npy")
    assert digest(donors) == panel["donors_sha256"]
    idx = covisitation.SequenceIndex([("train", donors, True)])
    tab = read_feeds("train")
    _, _, ho, h = feed_layout(tab)
    types = np.empty(len(idx.items), "i1")
    covisitation._gather(
        donors, ho, h, read_flat("train", "hist_event_type"), idx.starts, types
    )
    assert np.all(np.diff(idx.times) >= 0) and np.all(idx.lengths <= 256)
    first = np.zeros(int(idx.item_ids.max()) + 1, "i4")
    count = np.zeros_like(first)
    first[idx.item_ids] = idx.first
    count[idx.item_ids] = idx.count
    data = (
        idx.items,
        types,
        idx.starts,
        idx.lengths,
        idx.users,
        idx.times,
        first,
        count,
        idx.occ_sequence,
        idx.occ_position,
    )
    rep = dict(
        donors=len(donors),
        donors_sha256=digest(donors),
        donor_events=len(idx.items),
        distinct_donor_items=len(idx.item_ids),
        splits={},
    )
    print("donor index", rep, flush=True)
    for s in ("train", "val", "test"):
        ready = OUT / f"history-{s}.json"
        if ready.exists():
            rep["splits"][s] = json.loads(ready.read_text())
            continue
        tab = read_feeds(s)
        co, n, ho, h = feed_layout(tab)
        ids = np.union1d(*arms().values()) if s == "train" else np.arange(len(n))
        starts = np.r_[0, n[ids].cumsum()]
        if s == "train":
            with np.load(OUT / "raw/train/roster.npz") as z:
                np.testing.assert_array_equal(ids, z["ids"])
                np.testing.assert_array_equal(starts, z["starts"])
        uid = tab["user_id"].to_numpy()
        ts = tab["timestamp"].to_numpy()
        ci, hi, hpos = (
            read_flat(s, name) for name in ("cand_item_id", "hist_item_id", "hist_hpos")
        )
        matrix = np.lib.format.open_memmap(
            OUT / f"history-{s}.pending",
            mode="w+",
            dtype="f4",
            shape=(int(starts[-1]), len(NAMES)),
        )
        nonzero = np.zeros(len(NAMES), "i8")
        checks = 0
        for i in range(0, len(ids), 512):
            sel = ids[i : i + 512]
            off = starts[i : i + len(sel)] - starts[i]
            span = slice(starts[i], starts[i + len(sel)])
            x = np.zeros((span.stop - span.start, len(NAMES)), "f4")
            score(sel, co, n, ho, h, uid, ts, ci, hi, hpos, off, x, *data)
            if i in (0, (len(ids) // 1024) * 512, ((len(ids) - 1) // 512) * 512):
                nd = np.flatnonzero(x[:, 0] > 0)[:6]
                if not nd.size:
                    nd = np.flatnonzero(x[:, 3] > 0)[:6]
                for row in np.r_[nd, np.arange(min(3, len(x)))]:
                    local = np.searchsorted(off, row, side="right") - 1
                    f = sel[local]
                    k = row - off[local]
                    brute = manual(
                        f,
                        k,
                        co,
                        n,
                        ho,
                        h,
                        uid,
                        ts,
                        ci,
                        hi,
                        hpos,
                        idx,
                        types,
                        first,
                        count,
                        idx.items,
                    )
                    np.testing.assert_allclose(x[row], brute, rtol=2e-5, atol=2e-6)
                    checks += 1
            assert np.isfinite(x).all()
            matrix[span] = x
            nonzero += (x > 0).sum(axis=0)
            if i % 16384 == 0:
                print("history", s, i, len(ids), flush=True)
        matrix.flush()
        del matrix
        (OUT / f"history-{s}.pending").replace(OUT / f"history-{s}.npy")
        r = rep["splits"][s] = dict(
            feeds=len(ids),
            rows=int(starts[-1]),
            nonzero=nonzero.tolist(),
            manual_checks=checks,
            columns=NAMES,
            ids_sha256=digest(ids.astype("<i8")),
        )
        json_out(ready, r)
    for p in (OUT / "features.json", Path(__file__).with_name("features.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
