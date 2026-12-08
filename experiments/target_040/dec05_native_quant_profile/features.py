"""Measure coarse signed coordinate support in the published item, user and personal history vectors."""

import json
from pathlib import Path
import numba as nb
import numpy as np
from avito_ranker.data.flatten import (
    feed_layout,
    read_feeds,
    read_flat,
    read_item_embeddings,
    rows_of_feeds,
)
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_teacher_gate.fit import DEST, NATIVE, source

OUT = DEST.parent / "dec05_native_quant_profile"
ROSTER = "3478a56abb90207d696ff326569551cdef51b6c9ccf37545cff508f369bb17be"
GEO = (
    "item_missing",
    "user_missing",
    "history_valid_frac",
    "user_cosine",
    "recent_mean_cosine",
)
AMP = (
    "radius_minus_256",
    "largest_abs_coordinate",
    "zero_count",
    "tail_ge48_count",
    "mean_abs_coordinate",
)
AGREE = (
    "user_zero_excess",
    "user_tail_excess",
    "user_tail_signed",
    "history_zero_excess",
    "history_tail_excess",
    "history_tail_signed",
    "same_category_zero_excess",
    "same_category_tail_excess",
    "same_category_tail_signed",
)
NAMES = GEO + AMP + AGREE


@nb.njit(parallel=True, cache=True)
def measure(ids, co, n, ho, h, ci, hi, hcat, cc, bank, users, starts):
    out = np.zeros((starts[-1], len(NAMES)), np.float32)
    for i in nb.prange(len(ids)):
        f = ids[i]
        user = users[f]
        un = 0.0
        uz = 0.0
        ul = 0.0
        for k in range(128):
            v = np.int64(user[k])
            un += v * v
            uz += v == 0
            ul += abs(v) >= 48
        un = np.sqrt(un)
        hs = np.zeros((65, 128, 4), np.float64)
        ws = np.zeros(65, np.float64)
        hgood = 0
        for j in range(min(48, h[f])):
            index = hi[ho[f] + j]
            cat = hcat[ho[f] + j]
            if index < 0:
                continue
            v = bank[index]
            vn = 0.0
            for k in range(128):
                vn += np.int64(v[k]) * np.int64(v[k])
            if vn == 0:
                continue
            w = 0.97**j
            vn = np.sqrt(vn)
            hgood += 1
            for side in range(2):
                c = 64 if side == 0 else np.int64(cat)
                ws[c] += w
                for k in range(128):
                    q = np.int64(v[k])
                    big = abs(q) >= 48
                    hs[c, k, 0] += w * (q == 0)
                    hs[c, k, 1] += w * big
                    hs[c, k, 2] += w * big * np.sign(q)
                    hs[c, k, 3] += w * q / vn
        averages = np.zeros((65, 2), np.float64)
        for c in range(65):
            if ws[c] > 0:
                for k in range(128):
                    for d in range(4):
                        hs[c, k, d] /= ws[c]
                    averages[c, 0] += hs[c, k, 0] / 128.0
                    averages[c, 1] += hs[c, k, 1] / 128.0
        for j in range(n[f]):
            z = out[starts[i] + j]
            idx = ci[co[f] + j]
            cat = int(cc[co[f] + j])
            z[1] = un == 0
            z[2] = hgood / max(1, min(48, h[f]))
            z[0] = idx < 0
            if idx < 0:
                continue
            v = bank[idx]
            vn = 0.0
            large = 0.0
            zero = 0.0
            m = 0
            av = 0.0
            ud = 0.0
            hd = 0.0
            uzero = 0.0
            ularge = 0.0
            usign = 0.0
            a = np.zeros((2, 3), np.float64)
            for k in range(128):
                b = np.int64(v[k])
                u = np.int64(user[k])
                size = abs(b)
                big = size >= 48
                sg = np.sign(b) * big
                empty = b == 0
                vn += b * b
                large += big
                zero += empty
                m = max(m, size)
                av += size
                ud += b * u
                hd += b * hs[64, k, 3]
                uzero += empty * (u == 0)
                ularge += big * (abs(u) >= 48)
                usign += sg * np.sign(u) * (abs(u) >= 48)
                for at in range(2):
                    c = 64 if at == 0 else np.int64(cat)
                    a[at, 0] += empty * hs[c, k, 0]
                    a[at, 1] += big * hs[c, k, 1]
                    a[at, 2] += sg * hs[c, k, 2]
            vn = np.sqrt(vn)
            z[0] = vn == 0
            if vn == 0:
                continue
            z[3] = ud / max(un * vn, 1.0)
            z[4] = hd / vn
            z[5] = vn - 256.0
            z[6] = m
            z[7] = zero
            z[8] = large
            z[9] = av / 128.0
            if un > 0:
                if zero > 0:
                    z[10] = uzero / zero - uz / 128.0
                if large > 0:
                    z[11] = ularge / large - ul / 128.0
                z[12] = usign / max(1.0, np.sqrt(large * ul))
            for at in range(2):
                c = 64 if at == 0 else np.int64(cat)
                loc = 13 + 3 * at
                if zero > 0:
                    z[loc] = a[at, 0] / zero - averages[c, 0]
                if large > 0:
                    z[loc + 1] = a[at, 1] / large - averages[c, 1]
                    z[loc + 2] = a[at, 2] / large
    return out


def audit(s):
    report = {}
    for name, b in (
        ("item", read_item_embeddings(s)),
        ("user", read_flat(s, "user_emb")),
    ):
        assert b.dtype == np.int8 and b.shape[1] == 128
        x = b[np.linspace(0, len(b) - 1, 4096, dtype="i8")].astype("f4")
        d = np.linalg.norm(x, axis=1)
        valid = d > 0
        v = x[valid]
        a = np.abs(v)
        f = np.column_stack([d[valid], (v == 0).mean(1), a.max(1), (a >= 48).sum(1)])
        report[name] = dict(
            shape=b.shape,
            dtype=str(b.dtype),
            sample=len(d),
            nonzero=int(valid.sum()),
            columns=["norm", "zero_share", "abs_max", "tail_ge48"],
            p05_median_p95=np.quantile(f, [0.05, 0.5, 0.95], axis=0).tolist(),
        )
    return report


def permutation(cat, item, missing, starts):
    # Within each query preserve category and availability. Sort IDs by a deterministic hash before rotating.
    group = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    uid = item.astype("u8")
    uid ^= uid >> np.uint64(16)
    uid *= np.uint64(0x9E3779B97F4A7C15)
    uid ^= uid >> np.uint64(31)
    cell = (group * 64 + cat.astype("i8")) * 2 + missing.astype("i8")
    order = np.lexsort((item, uid, cell))
    sorted_cell = cell[order]
    beg = np.r_[0, np.flatnonzero(sorted_cell[1:] != sorted_cell[:-1]) + 1]
    n = np.diff(np.r_[beg, len(order)])
    ix = np.arange(len(order))
    b = np.repeat(beg, n)
    sizes = np.repeat(n, n)
    perm = np.empty(len(order), "i4")
    perm[order] = order[b + (ix - b + sizes // 2) % sizes]
    assert np.array_equal(cell[perm], cell) and np.all(
        np.sort(perm) == np.arange(len(perm))
    )
    return perm


def run():
    if (OUT / "features.json").exists():
        return
    meta, _, _, _, _, canonical = source()
    meta = meta.select("feed_id", "fidx", "M")
    with np.load(NATIVE / "panel-context-gaps.npz") as z:
        roster = z["roster"]
        assert digest(roster) == ROSTER and len(roster) == 630241
        assert np.isin(meta["fidx"].to_numpy(), roster).all()
    rep = dict(
        roster_sha256=ROSTER,
        source_role_ids=canonical["split"]["role_feed_id_sha256"],
        history_events=48,
        decay=0.97,
        tails_absolute_at_least=48,
        geometry=GEO,
        amplitude=AMP,
        compatibility=AGREE,
        splits={},
    )
    for s in ("train", "val", "test"):
        ready = OUT / f"{s}.json"
        if ready.exists():
            rep["splits"][s] = json.loads(ready.read_text())
            continue
        phys = audit(s)
        tab = read_feeds(s)
        co, n, ho, h = feed_layout(tab)
        ids = meta["fidx"].to_numpy() if s == "train" else np.arange(len(n))
        starts = np.r_[0, n[ids].cumsum()]
        if s == "train":
            np.testing.assert_array_equal(
                tab["feed_id"].to_numpy()[ids], meta["feed_id"].to_numpy()
            )
        ci, hi, hc, cc, it, users = (
            read_flat(s, k)
            for k in (
                "cand_emb_idx",
                "hist_emb_idx",
                "hist_category_id",
                "cand_category_id",
                "cand_item_id",
                "user_emb",
            )
        )
        bank = read_item_embeddings(s)
        out = np.lib.format.open_memmap(
            OUT / f"{s}.pending",
            mode="w+",
            dtype="f4",
            shape=(int(starts[-1]), len(NAMES)),
        )
        cats = np.empty(starts[-1], "i1")
        item = np.empty(starts[-1], "i4")
        for j in range(0, len(ids), 512):
            sf = ids[j : j + 512]
            ss = starts[j : j + len(sf) + 1]
            sl = slice(ss[0], ss[-1])
            r = rows_of_feeds(co[sf], n[sf])
            hr = rows_of_feeds(ho[sf], np.minimum(48, h[sf]))
            assert np.all((cc[r] >= 0) & (cc[r] < 64)) and np.all(
                (hc[hr] >= 0) & (hc[hr] < 64)
            )
            out[sl] = measure(sf, co, n, ho, h, ci, hi, hc, cc, bank, users, ss - ss[0])
            cats[sl] = cc[r]
            item[sl] = it[r]
            if j % 16384 == 0:
                print("coordinate profile", s, j, len(ids), flush=True)
        assert np.isfinite(out).all()
        perm = permutation(cats, item, out[:, 0], starts)
        np.save(OUT / f"{s}-perm.npy", perm)
        select = np.unique(np.linspace(0, len(ids) - 1, 23, dtype="i8"))
        verified = 0
        # Independent dense formulas for radial, cosine, and user/within-category history support features.
        for j in select:
            f = ids[j]
            sl = slice(co[f], co[f] + n[f])
            q = np.flatnonzero(ci[sl] >= 0)
            if not len(q):
                continue
            k = q[len(q) // 2]
            idx = ci[co[f] + k]
            cv = bank[idx].astype("f8")
            uv = users[f].astype("f8")
            c = np.linalg.norm(cv)
            u = np.linalg.norm(uv)
            v = out[starts[j] + k]
            if not c:
                continue
            np.testing.assert_allclose(
                v[[3, 5, 6, 7, 8, 9]],
                [
                    cv @ uv / max(c * u, 1),
                    c - 256,
                    abs(cv).max(),
                    (cv == 0).sum(),
                    (abs(cv) >= 48).sum(),
                    abs(cv).mean(),
                ],
                atol=2e-6,
            )
            hist = np.arange(ho[f], ho[f] + min(h[f], 48))
            candcat = cc[co[f] + k]
            avail = hist[(hi[hist] >= 0) & (hc[hist] == candcat)]
            hh = bank[hi[avail]].astype("f8")
            good = np.linalg.norm(hh, axis=1) > 0
            avail = avail[good]
            hh = hh[good]
            big = abs(cv) >= 48
            if len(hh) and big.any():
                w = 0.97 ** (avail - ho[f])
                expected = np.average(
                    (
                        np.sign(hh[:, big]) * (abs(hh[:, big]) >= 48) * np.sign(cv[big])
                    ).mean(1),
                    weights=w,
                )
                np.testing.assert_allclose(v[18], expected, atol=2e-6)
            verified += 1
        rec = dict(
            feeds=len(ids),
            rows=int(starts[-1]),
            row_counts_missing=int((out[:, 0] > 0).sum()),
            shuffled_different_rows=int((perm != np.arange(len(perm))).sum()),
            fidx_sha256=digest(ids.astype("<i8")),
            checked=verified,
            physical=phys,
        )
        out.flush()
        del out
        (OUT / f"{s}.pending").replace(OUT / f"{s}.npy")
        json_out(ready, rec)
        rep["splits"][s] = rec
    for p in (OUT / "features.json", Path(__file__).with_name("features.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
