"""Recompute the category continuation features directly from published rows on 29 feeds per split."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.data.flatten import (
    read_flat,
    read_feeds,
    feed_layout,
    read_item_embeddings,
    rows_of_feeds,
)
from ..dec05_e125_packed.panel import json_out
from ..dec05_teacher_gate.fit import source
from .features import LIMIT, COMMON, EXTRA, OUT, folds, prior, extract


def run():
    if (OUT / "audit.json").exists():
        return json.loads((OUT / "audit.json").read_text())
    meta, raw, y, role, _, _ = source()
    del raw, y
    d0, pp, _ = prior(meta, role)
    known = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    u = meta["user_id"].to_numpy()
    assert not np.isin(u[u > 0], known[known > 0]).any()
    rep = dict(known_eval_buyer_overlap=0, probes={})
    for s in ("train", "val", "test"):
        tab = read_feeds(s)
        co, n, ho, h = feed_layout(tab)
        ids = meta["fidx"].to_numpy() if s == "train" else np.arange(len(n))
        tf = tab[ids]
        fo = folds(tf)
        days = np.clip(tf["timestamp"].to_numpy() // 86400 - d0, 0, len(pp) - 1)
        offset = n[ids].cumsum() - n[ids]
        it, hc, ev, src, ca = (
            read_flat(s, name)
            for name in (
                "hist_item_id",
                "hist_category_id",
                "hist_event_type",
                "hist_event_source",
                "cand_category_id",
            )
        )
        features = np.load(OUT / f"{s}.npy", mmap_mode="r")
        chosen = np.unique(np.linspace(0, len(ids) - 1, 7, dtype=int))
        raw_rows = rows_of_feeds(offset[chosen], n[ids[chosen]])
        data = [
            read_flat(s, name)
            for name in (
                "cand_category_id",
                "cand_emb_idx",
                "hist_item_id",
                "hist_category_id",
                "hist_event_type",
                "hist_event_source",
                "hist_emb_idx",
            )
        ]
        reconstructed, _ = extract(
            ids[chosen],
            co,
            n,
            ho,
            h,
            tab["feed_id"].to_numpy(),
            *data,
            read_item_embeddings(s),
            pp[days[chosen], fo[chosen]],
            np.r_[0, n[ids[chosen]].cumsum()],
        )
        np.testing.assert_array_equal(features[raw_rows], reconstructed)
        probes = 0
        worst = 0.0
        for i in np.linspace(0, len(ids) - 1, 37, dtype=int):
            f = ids[i]
            row = np.arange(ho[f], ho[f] + min(h[f], LIMIT))
            row = row[it[row] > 0]
            row = row[np.r_[True, np.diff(it[row]) != 0]] if len(row) else row
            if len(row) < 12:
                continue
            category = hc[row]
            event = ev[row]
            ss = src[row]
            positions = np.arange(3, len(row) - 3)
            mass = 2.0 ** (-((positions - 3) // 16) / 2)
            cond = (
                (0.06 + 1.5 * (category[positions + 1] == category[0]))
                * (0.4 + 0.9 * (category[positions + 2] == category[1]))
                * (0.6 + 0.65 * (category[positions + 3] == category[2]))
            )
            act = (
                cond
                * (0.5 + 0.7 * (event[positions + 1] == event[0]))
                * (0.65 + 0.55 * (ss[positions + 1] == ss[0]))
                * (0.8 + 0.35 * (event[positions + 2] == event[1]))
            )
            shuffled = cond.copy()
            hashed = int(tf["feed_id"][int(i)]) % 104729
            for b in range(3, len(row) - 3, 16):
                for kind in (False, True):
                    bs = np.flatnonzero(
                        (positions >= b)
                        & (positions < b + 16)
                        & ((event[positions] != 1) == kind)
                    )
                    if len(bs) > 1:
                        shift = 1 + (hashed + 17 * b + 13 * int(kind)) % (len(bs) - 1)
                        shuffled[bs] = cond[np.roll(bs, -shift)]
            np.testing.assert_array_equal(np.sort(cond), np.sort(shuffled))
            np.testing.assert_allclose(mass @ cond, mass @ shuffled)
            cols = [0, 1, 2, len(COMMON), len(COMMON) + 1, len(COMMON) + len(EXTRA)]
            for j in np.unique(np.linspace(0, n[f] - 1, 5, dtype=int)):
                c = ca[co[f] + j]
                cnew = category[positions] == c
                p0 = pp[days[i], fo[i], c]
                pc = (mass @ cnew + 4 * p0) / (mass.sum() + 4)

                def build(m):
                    return np.log(
                        ((mass * m) @ cnew + 3 * pc) / ((mass * m).sum() + 3) / pc
                    )

                expected = np.array(
                    [
                        np.log(p0),
                        np.log(
                            ((ca[co[f] : co[f] + n[f]] == c).sum() + 2 * p0)
                            / (n[f] + 2)
                            / p0
                        ),
                        np.log(pc / p0),
                        build(cond),
                        build(act),
                        build(shuffled),
                    ]
                )
                actual = features[offset[i] + j, cols]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)
                worst = max(worst, float(abs(actual - expected).max()))
                probes += 1
        assert probes > 30
        rep["probes"][s] = dict(
            candidates=probes,
            largest_abs_error=worst,
            bitwise_recomputed_rows=len(raw_rows),
        )
    for p in (OUT / "audit.json", Path(__file__).with_name("audit.json")):
        json_out(p, rep)
    return rep
