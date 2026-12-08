"""Estimate the successor distribution of recurring contexts within one buyer's observed past."""

from pathlib import Path
import json
import numba as nb
import numpy as np
from avito_ranker.data.flatten import (
    feed_layout,
    read_feeds,
    read_flat,
    read_item_embeddings,
)
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_native_quant_profile.features import OUT as PROFILE, ROSTER
from ..dec05_teacher_gate.fit import NATIVE, source
from ..fdx_pilot import blend

OUT = PROFILE.parent / "dec05_personal_successors"
CATS = 64
LIMIT = 128
COMMON = (
    "population_category",
    "supply_over_population",
    "history_over_population",
    "recent_category_share",
    "history_given_category_cos",
    "history_global_cos",
)
EXTRA = (
    "category_suffix_lift",
    "action_suffix_lift",
    "semantic_suffix_lift",
    "semantic_typed_support",
    "next_item_global_cos_shift",
    "next_item_category_cos_shift",
    "category_return_given_switch",
    "context_effective_support",
)
MODES = ("marginals", "shuffled", "true")


def folds(meta):
    u = meta["user_id"].to_numpy().astype("i8")
    f = meta["feed_id"].to_numpy().astype("i8")
    k = np.where(u > 0, u, -1 - f).astype("u8")
    k = (k ^ (k >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    k = (k ^ (k >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((k ^ (k >> np.uint64(31))) % 4).astype("i8")


@nb.njit(cache=True)
def popcounts(ids, day, fold, ho, h, histcat, hitem, days):
    count = np.zeros((days, 4, CATS), "i8")
    for j in range(len(ids)):
        f = ids[j]
        prev = -1
        for a in range(min(64, h[f])):
            pos = ho[f] + a
            it = hitem[pos]
            cat = histcat[pos]
            if it <= 0 or it == prev:
                continue
            count[day[j], fold[j], cat] += 1
            prev = it
    return count


def prior(meta, role):
    f = read_feeds("train")
    _, _, ho, h = feed_layout(f)
    banned = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    user = meta["user_id"].to_numpy()
    seen = meta["timestamp"].to_numpy()
    a = np.flatnonzero((role == 0) & ~((user > 0) & np.isin(user, banned)))
    # One observation per known buyer; choose the earliest snapshot without any outcome labels.
    key = np.where(
        user[a] > 0, user[a], -1 - meta["feed_id"].to_numpy()[a].astype("i8")
    )
    ix = np.lexsort((a, seen[a], key))
    keep = a[ix[np.r_[True, np.diff(key[ix]) != 0]]]
    days = seen[keep].astype("i8") // 86400
    d0 = int(days.min())
    ids = meta["fidx"].to_numpy()[keep]
    counts = popcounts(
        ids,
        days - d0,
        folds(meta)[keep],
        ho,
        h,
        read_flat("train", "hist_category_id"),
        read_flat("train", "hist_item_id"),
        int(days.max() - d0) + 1,
    )
    prefixes = np.concatenate([np.zeros((1, 4, CATS), "i8"), counts.cumsum(0)])
    other = prefixes.sum(1, keepdims=True) - prefixes
    probs = (other + 1) / (other.sum(2, keepdims=True) + CATS)
    np.testing.assert_allclose(probs.sum(2), 1)
    return (
        d0,
        probs,
        dict(
            donors=len(ids),
            fidx_sha256=digest(ids.astype("<i8")),
            first_utc_day=d0,
            last_utc_day=int(days.max()),
            votes=int(counts.sum()),
            buyer_folds=4,
        ),
    )


@nb.njit(cache=True)
def contexts(hc, ev, src, vec, valid, n, q, feed):
    w = np.zeros((n, 4), np.float64)
    if n < q + 7:
        return w, w.copy(), 0
    for j in range(q + 3, n - 3):
        mass = 2.0 ** (-((j - q - 3) // 16) / 2.0)
        first = hc[q] == hc[j + 1]
        second = hc[q + 1] == hc[j + 2]
        third = hc[q + 2] == hc[j + 3]
        cat = (0.06 + 1.5 * first) * (0.4 + 0.9 * second) * (0.6 + 0.65 * third)
        current = (
            cat
            * (0.5 + 0.7 * (ev[q] == ev[j + 1]))
            * (0.65 + 0.55 * (src[q] == src[j + 1]))
            * (0.8 + 0.35 * (ev[q + 1] == ev[j + 2]))
        )
        s1 = 0.0
        s2 = 0.0
        if valid[q] and valid[j + 1]:
            s1 = np.dot(vec[q], vec[j + 1])
        if valid[q + 1] and valid[j + 2]:
            s2 = np.dot(vec[q + 1], vec[j + 2])
        semantic = current * np.exp(min(4.0, 2.8 * s1 + 1.2 * s2))
        w[j, 0] = mass
        w[j, 1] = mass * cat
        w[j, 2] = mass * current
        w[j, 3] = mass * semantic
    sham = w.copy()
    moved = 0
    # Cyclic destination rotation inside a single person's age block and target-action stratum.
    for block in range(q + 3, n - 3, 16):
        for kind in range(2):
            idx = np.empty(16, np.int64)
            sz = 0
            for j in range(block, min(block + 16, n - 3)):
                if (ev[j] != 1) == (kind == 1):
                    idx[sz] = j
                    sz += 1
            if sz < 2:
                continue
            shift = 1 + (int(feed) % 104729 + 17 * block + 13 * kind) % (sz - 1)
            for k in range(sz):
                sham[idx[k]] = w[idx[(k + shift) % sz]]
            moved += sz
    return w, sham, moved


@nb.njit(cache=True)
def distribution(w, hc, prior, n):
    counts = np.zeros((4, CATS))
    totals = np.zeros(4)
    for j in range(n):
        for k in range(4):
            counts[k, hc[j]] += w[j, k]
            totals[k] += w[j, k]
    p = (counts[0] + 4 * prior) / (totals[0] + 4)
    cond = np.empty((3, CATS))
    for k in range(3):
        cond[k] = (counts[k + 1] + 3 * p) / (totals[k + 1] + 3)
    return counts, totals, p, cond


@nb.njit(cache=True)
def vectors(w, hc, v, valid, n):
    # Global + in-category signed prototypes. The semantic row uses the same prior mass as a marginal row.
    center = np.zeros((2, CATS + 1, 128), "f4")
    sup = np.zeros((2, CATS + 1))
    for j in range(n):
        if not valid[j] or w[j, 0] == 0:
            continue
        for mode in range(2):
            a = np.float32(w[j, 3 * mode])
            for target in range(2):
                c = np.int64(hc[j]) if target == 0 else CATS
                sup[mode, c] += a
                for d in range(128):
                    center[mode, c, d] += a * v[j, d]
    for c in range(CATS + 1):
        center[0, c] /= np.float32(max(1.0e-6, sup[0, c]))
        center[1, c] = (center[1, c] + np.float32(3.0) * center[0, c]) / np.float32(
            sup[1, c] + 3.0
        )
    return center


@nb.njit(parallel=True, cache=True)
def extract(
    ids, co, n, ho, h, feeds, cc, ci, hitem, hcat, he, hs, hi, bank, prior, starts
):
    x = np.zeros((starts[-1], len(COMMON) + 2 * len(EXTRA)), "f4")
    diag = np.zeros((len(ids), 6), "f8")
    for i in nb.prange(len(ids)):
        f = ids[i]
        size = min(LIMIT, h[f])
        hc = np.zeros(size, np.int32)
        ev = np.zeros_like(hc)
        src = np.zeros_like(hc)
        v = np.zeros((size, 128), "f4")
        valid = np.zeros(size, np.bool_)
        length = 0
        prev = -1
        for a in range(size):
            r = ho[f] + a
            it = hitem[r]
            if it <= 0 or prev == it:
                continue
            j = length
            length += 1
            prev = it
            hc[j] = hcat[r]
            ev[j] = he[r]
            src[j] = hs[r]
            e = hi[r]
            if e >= 0:
                v[j] = bank[e]
                norm = np.sqrt(np.dot(v[j], v[j]))
                if norm > 0:
                    v[j] /= norm
                    valid[j] = True
        p0 = prior[i]
        w, sh, moved = contexts(hc, ev, src, v, valid, length, 0, feeds[f])
        counts, total, p, cond = distribution(w, hc, p0, length)
        temp, st, sp, scond = distribution(sh, hc, p0, length)
        assert np.max(np.abs(total - st)) < 0.000002 and np.max(np.abs(sp - p)) < 1e-10
        cen = vectors(w, hc, v, valid, length)
        scen = vectors(sh, hc, v, valid, length)
        supply = np.zeros(CATS)
        recent = np.zeros(CATS)
        rm = 0.0
        for j in range(n[f]):
            supply[cc[co[f] + j]] += 1
        for j in range(min(8, length)):
            recent[hc[j]] += 0.8**j
            rm += 0.8**j
        if length >= 9:
            a, b, _ = contexts(hc, ev, src, v, valid, length, 1, feeds[f])
            _, _, actual, aa = distribution(a, hc, p0, length)
            _, _, _, bb = distribution(b, hc, p0, length)
            diag[i, 0] = 1
            diag[i, 1] = -np.log(actual[hc[0]])
            diag[i, 2] = -np.log(aa[2, hc[0]])
            diag[i, 3] = -np.log(bb[2, hc[0]])
        diag[i, 4] = moved
        diag[i, 5] = max(0, length - 6)
        for j in range(n[f]):
            r = co[f] + j
            c = cc[r]
            ix = ci[r]
            u = np.zeros(128, "f4")
            if ix >= 0:
                u[:] = bank[ix]
                norm = np.sqrt(np.dot(u, u))
                if norm > 0:
                    u /= norm
            z = x[starts[i] + j]
            z[0] = np.log(p0[c])
            z[1] = np.log((supply[c] + 2 * p0[c]) / (n[f] + 2) / p0[c])
            z[2] = np.log(p[c] / p0[c])
            z[3] = recent[c] / max(1.0, rm)
            z[4] = np.dot(u, cen[0, c])
            z[5] = np.dot(u, cen[0, CATS])
            for arm in range(2):
                cv = cen if arm == 0 else scen
                ct = counts if arm == 0 else temp
                cp = cond if arm == 0 else scond
                ix2 = len(COMMON) + arm * len(EXTRA)
                for k in range(3):
                    z[ix2 + k] = np.log(cp[k, c] / p[c])
                z[ix2 + 3] = np.log1p(ct[3, c])
                z[ix2 + 4] = np.dot(u, cv[1, CATS]) - z[5]
                z[ix2 + 5] = np.dot(u, cv[1, c]) - z[4]
                if length and hc[0] != c:
                    z[ix2 + 6] = np.log(cp[1, c] / p[c])
                z[ix2 + 7] = np.log1p(total[3]) / (1 + np.log1p(total[0]))
    return x, diag


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / "features.json").exists():
        return
    meta, raw, y, role, prob, canonical = source()
    del raw, y
    with np.load(NATIVE / "panel-context-gaps.npz") as z:
        assert (
            len(z["roster"]) == 630241
            and digest(z["roster"]) == ROSTER
            and np.isin(meta["fidx"].to_numpy(), z["roster"]).all()
        )
    d0, priorbank, donor = prior(meta, role)
    rep = dict(
        roster_sha256=ROSTER,
        prior=donor,
        common=COMMON,
        extra=EXTRA,
        source_roles=canonical["split"]["role_feed_id_sha256"],
        splits={},
    )
    for s in ("train", "val", "test"):
        ready = OUT / f"{s}-features.json"
        if ready.exists():
            rep["splits"][s] = json.loads(ready.read_text())
            continue
        table = read_feeds(s)
        co, n, ho, h = feed_layout(table)
        ids = meta["fidx"].to_numpy() if s == "train" else np.arange(len(n))
        t = table[ids]
        u = t["user_id"].to_numpy()
        fid = t["feed_id"].to_numpy()
        if s == "train":
            np.testing.assert_array_equal(fid, meta["feed_id"].to_numpy())
        d = (t["timestamp"].to_numpy().astype("i8") // 86400 - d0).clip(
            0, len(priorbank) - 1
        )
        pp = priorbank[d, folds(t)]
        starts = np.r_[0, n[ids].cumsum()]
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
        bank = read_item_embeddings(s)
        feeds = table["feed_id"].to_numpy()
        X = np.lib.format.open_memmap(
            OUT / f"{s}.partial.npy",
            mode="w+",
            dtype="f4",
            shape=(int(starts[-1]), len(COMMON) + 2 * len(EXTRA)),
        )
        diag = np.empty((len(ids), 6))
        for i in range(0, len(ids), 512):
            ss = starts[i : i + 513]
            fs = ids[i : i + 512]
            sl = slice(i, i + len(fs))
            X[ss[0] : ss[-1]], diag[sl] = extract(
                fs, co, n, ho, h, feeds, *data, bank, pp[sl], ss - ss[0]
            )
            if i % 16384 == 0:
                print("history", s, i, len(ids), flush=True)
        assert np.isfinite(X).all() and np.isfinite(diag).all()
        changed = np.mean(
            np.any(
                np.abs(
                    X[:, len(COMMON) : len(COMMON) + len(EXTRA)]
                    - X[:, len(COMMON) + len(EXTRA) :]
                )
                > 1e-6,
                axis=1,
            )
        )
        X.flush()
        del X
        (OUT / f"{s}.partial.npy").replace(OUT / f"{s}.npy")
        used = (diag[:, 0] > 0) & (
            (role == 1) if s == "train" else np.ones(len(ids), bool)
        )
        difference = diag[used, 2] - diag[used, 3]
        stats = {
            "delta_nll": float(difference.mean()),
            "cluster_bootstrap_ci95": blend.bootstrap(
                difference, u[used], fid[used], 224061
            ),
            "lower_loss_feeds": int((difference < -1e-12).sum()),
            "higher_loss_feeds": int((difference > 1e-12).sum()),
        }
        rec = dict(
            feeds=len(ids),
            rows=int(starts[-1]),
            fidx_sha256=digest(ids.astype("<i8")),
            available_hist_witness=int(used.sum()),
            witness_nll=dict(
                zip(("marginals", "true", "shuffled"), diag[used, 1:4].mean(0).tolist())
            ),
            true_minus_shuffled_witness_nll=stats,
            permuted_successors=int(diag[:, 4].sum()),
            eligible_successors=int(diag[:, 5].sum()),
            changed_row_fraction=float(changed),
        )
        json_out(ready, rec)
        rep["splits"][s] = rec
    for p in (OUT / "features.json", Path(__file__).with_name("features.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
