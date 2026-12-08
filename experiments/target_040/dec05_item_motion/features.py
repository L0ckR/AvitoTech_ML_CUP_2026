"""Measure movement of candidate and historical item embeddings using this impression only."""

import json
from time import monotonic
import numpy as np
from ..dec04_ensemble.mixer import layout
from ..dec04_signal.competition import load
from ..dec04_signal.semantic import bank
from .catalog import CAT, OUT

HISTORY = 64
COMMON = [
    "has_past",
    "moved",
    "direction_comparable",
    "distance",
    "past_exposures",
    "days_since_source",
    "raw_user",
    "recent_cos",
    "nearest_cos",
    "nearest_nonself_cos",
    "near_same_category_cos",
    "same_id_in_history",
    "history_moved_fraction",
    "same_category_history_fraction",
]
CLASSIC = ["candidate_motion_user", "candidate_motion_recent32"]
JOINT = [
    "candidate_motion_recent8",
    "candidate_motion_typed",
    "history_motion_recent8",
    "history_motion_recent32",
    "history_motion_typed",
    "co_motion_recent8",
    "co_motion_recent32",
    "co_motion_typed",
    "candidate_motion_at_nearest_nonself",
    "history_motion_at_nearest_nonself",
    "co_motion_at_nearest_nonself",
    "nearest_old_to_new",
    "nearest_category_old_to_new",
    "nearest_positive_movement",
    "nearest_negative_movement",
    "same_id_similarity_to_previous_history",
    "same_id_candidate_motion_user",
    "neighbour_choice_margin",
    "old_history_movement_towards_user",
    "candidate_motion_same_category_history",
    "history_motion_same_category",
    "co_motion_same_category",
]


def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1.0e-8)


def joined(keys, base):
    pos = np.searchsorted(base, keys).clip(0, len(base) - 1)
    return np.where((keys > 0) & (keys == base[pos]), pos, -1).astype("i4")


def compact_past(split):
    source_ids = np.load(CAT / "item-ids.npy", mmap_mode="r")
    all_ix = np.load(OUT / "train-index.npy", mmap_mode="r")
    positions = [
        joined(load(split, f"{stem}_item_id"), source_ids) for stem in ("cand", "hist")
    ]
    want = np.unique(np.concatenate([v[v >= 0] for v in positions]))
    want = want[all_ix[want] >= 0]
    old = all_ix[want]
    order = np.argsort(old)
    values = bank("train")[old[order]]
    local = np.full(len(source_ids), -1, "i4")
    local[want[order]] = np.arange(len(want), dtype="i4")
    compact = [np.where(v >= 0, local[v], -1) for v in positions]
    return positions[0], compact[0], compact[1], values


def next_in_group(groups, random):
    order = np.lexsort((random, groups))
    gs = groups[order]
    offsets = np.r_[0, np.flatnonzero(gs[:-1] != gs[1:]) + 1]
    end = np.r_[offsets[1:] - 1, len(order) - 1]
    donor = np.roll(order, -1)
    donor[end] = order[offsets]
    out = np.empty_like(donor)
    out[order] = donor
    return out


def placebo(ids, cat, delta, current):
    # The donor direction must belong to another item in this same request. Repeated
    # historical occurrences of an ID receive the same counterfactual direction.
    mag = np.linalg.norm(delta, axis=1)
    eligible = np.flatnonzero((mag > 1.0e-5) & (ids > 0))
    good = np.zeros(len(ids), "?")
    fake = np.zeros_like(delta)
    if not len(eligible):
        return good, fake
    keys, first, rev = np.unique(ids[eligible], return_index=True, return_inverse=True)
    loc = eligible[first]
    hh = keys.astype("u8") * np.uint64(11400714819323198485)
    cc = cat[loc].astype("i4")
    broad = next_in_group(cc, hh)
    bins = np.searchsorted([0.015, 0.035, 0.075, 0.15, 0.4], mag[loc])
    narrow = next_in_group(cc * 8 + bins, hh)
    me = np.arange(len(loc))
    donor = np.where(narrow != me, narrow, broad)
    ok = donor[rev] != rev
    target = eligible[ok]
    source = loc[donor[rev[ok]]]
    good[target] = True
    # Both original versions have unit length. Rotate the borrowed displacement to
    # preserve not only its length but also the unit norm of the counterfactual old item.
    current_t = current[target]
    m = mag[target, None]
    direction = delta[source] / mag[source, None]
    tangent = (
        direction - np.einsum("ij,ij->i", current_t, direction)[:, None] * current_t
    )
    stable = np.linalg.norm(tangent, axis=1) > 1.0e-6
    good[target[~stable]] = False
    unit_t = norm(tangent[stable])
    m = m[stable]
    fake[target[stable]] = (0.5 * m * m) * current_t[stable] + (
        m * np.sqrt(np.maximum(0, 1 - 0.25 * m * m))
    ) * unit_t
    return good, fake


def top_without_self(sim, valid):
    m = len(sim)
    ix = np.argmax(np.where(valid, sim, -2), axis=1)
    any = valid.any(1)
    idx = np.arange(m)
    return ix, np.where(any, sim[idx, ix], 0), any


def weighted(a):
    s = a.sum()
    return a / max(s, 1.0e-6)


def measure(c, h, dc, dh, samecat, equal, old_c, old_h, weights, typ, u, sim, h_index):
    num = len(c)
    rows = np.arange(num)
    sdc = dc @ h.T
    sdh = c @ dh.T
    cross = dc @ dh.T
    weights8, w32, wt = weights
    nearest, _, seen = h_index
    pair = (old_c[:, None] & old_h[None, :]) & ~equal
    safe = pair.any(1)
    oldsim = sim - sdc - sdh + cross
    old_ix, oldmax, _ = top_without_self(oldsim, pair)
    new_ix, newmax, _ = top_without_self(sim, pair)
    add = sdc + sdh - cross
    bycat = pair & samecat
    _, nn, _ = top_without_self(sim, bycat)
    _, oo, _ = top_without_self(oldsim, bycat)
    wcat = samecat * w32[None, :]
    wcat /= wcat.sum(1, keepdims=True).clip(min=1.0e-7)
    a = np.where(pair, add, -2).max(1)
    b = np.where(pair, add, 2).min(1)
    exact = (old_c[:, None] & old_h[None, :]) & equal
    count = exact.sum(1).clip(min=1)
    chuser = dc @ u
    out = np.column_stack(
        (
            chuser,
            sdc @ w32,
            sdc @ weights8,
            sdc @ wt,
            sdh @ weights8,
            sdh @ w32,
            sdh @ wt,
            cross @ weights8,
            cross @ w32,
            cross @ wt,
            np.where(seen, sdc[rows, nearest], 0),
            np.where(seen, sdh[rows, nearest], 0),
            np.where(seen, cross[rows, nearest], 0),
            newmax - oldmax,
            nn - oo,
            np.where(safe, a, 0),
            np.where(safe, b, 0),
            (sdh * exact).sum(1) / count,
            chuser * exact.any(1),
            np.where(safe, sim[rows, new_ix] - sim[rows, old_ix], 0),
            np.where(seen, (dh @ u)[nearest], 0),
            (sdc * wcat).sum(1),
            (sdh * wcat).sum(1),
            (cross * wcat).sum(1),
        )
    )
    assert out.shape == (num, len(CLASSIC) + len(JOINT))
    out *= 40
    out[:, [7, 8, 9, 12, 23]] *= 3
    return np.clip(out, -12, 12).astype("f4")


def infer(split):
    f, off, n, g = layout(split)
    catpos, ci, hi, past = compact_past(split)
    h_off = f["hist_off"].to_numpy()
    hh = f["H"].to_numpy()
    timestamps = f["timestamp"].to_numpy()
    idx = load(split, "cand_emb_idx")
    hidx = load(split, "hist_emb_idx")
    cat = load(split, "cand_category_id")
    hcat = load(split, "hist_category_id")
    item = load(split, "cand_item_id")
    hitem = load(split, "hist_item_id")
    et = load(split, "hist_event_type")
    user = norm(load(split, "user_emb").astype("f4"))
    now = np.array(bank(split))
    when = np.load(OUT / "last-time.npy", mmap_mode="r")
    counts = np.load(CAT / "item-count.npy", mmap_mode="r")
    width = len(COMMON) + 2 * (len(CLASSIC) + len(JOINT))
    dest = np.empty((len(idx), width), "f4")
    cnt = {
        k: 0
        for k in (
            "candidates",
            "past_candidates",
            "changed_candidates",
            "comparable_candidates",
            "matched_history",
            "history",
            "changed_history",
            "comparable_history",
            "same_id_candidates",
        )
    }
    sample = []
    tm = monotonic()
    for i, (start, count) in enumerate(zip(off, n)):
        sl = slice(start, start + count)
        hrows = np.arange(h_off[i], h_off[i] + min(hh[i], HISTORY))
        if len(hrows):
            _, first = np.unique(hitem[hrows], return_index=True)
            hrows = hrows[np.sort(first)]
            hrows = hrows[(hidx[hrows] >= 0) & (hitem[hrows] > 0)]
        hnum = len(hrows)
        ia = idx[sl]
        c = norm(now[np.maximum(ia, 0)].astype("f4"))
        c[ia < 0] = 0
        pic = ci[sl]
        oldc = norm(past[np.maximum(0, pic)].astype("f4"))
        okc = (
            (pic >= 0)
            & (ia >= 0)
            & (np.sum(c * c, 1) > 0.9)
            & (np.sum(oldc * oldc, 1) > 0.9)
        )
        dc = (c - oldc) * okc[:, None]
        h = norm(now[hidx[hrows]].astype("f4"))
        oldh = norm(past[np.maximum(0, hi[hrows])].astype("f4"))
        okh = (
            (hi[hrows] >= 0) & (np.sum(h * h, 1) > 0.9) & (np.sum(oldh * oldh, 1) > 0.9)
        )
        dh = (h - oldh) * okh[:, None]
        mags = np.linalg.norm(dc, axis=1)
        orig = np.r_[dc, dh]
        ids = np.r_[item[sl], hitem[hrows]]
        categories = np.r_[cat[sl], hcat[hrows]]
        current = np.r_[c, h]
        good, null = placebo(ids, categories, orig, current)
        real = orig * good[:, None]
        np.testing.assert_allclose(
            np.linalg.norm(null, axis=1),
            np.linalg.norm(real, axis=1),
            rtol=3e-5,
            atol=1.0e-7,
        )
        if i % 127 == 0:
            np.testing.assert_allclose(
                np.linalg.norm((current - null)[good], axis=1), 1.0, rtol=0, atol=2.0e-5
            )
        if i % 127 == 0:
            sample.extend(mags[mags > 1.0e-5].tolist())
        cnt["candidates"] += count
        cnt["past_candidates"] += okc.sum()
        cnt["changed_candidates"] += (mags > 1.0e-5).sum()
        cnt["comparable_candidates"] += good[:count].sum()
        cnt["history"] += hnum
        cnt["matched_history"] += okh.sum()
        cnt["changed_history"] += (np.linalg.norm(dh, axis=1) > 1.0e-5).sum()
        cnt["comparable_history"] += good[count:].sum()
        dct, dht = real[:count], real[count:]
        dcf, dhf = null[:count], null[count:]
        if not hnum:
            h = np.zeros((1, 128), "f4")
            dht = h
            dhf = h
            okh = np.zeros(1, "?")
            hcats = np.array([-1])
            hist_ids = np.array([-1])
            typ = np.zeros(1, bool)
            rank = np.array([0])
        else:
            hcats = hcat[hrows]
            hist_ids = hitem[hrows]
            typ = et[hrows] != 1
            rank = hrows - h_off[i]
        sim = c @ h.T
        same = cat[sl, None] == hcats[None, :]
        eq = item[sl, None] == hist_ids[None, :]
        cnt["same_id_candidates"] += eq.any(1).sum()
        avail = np.full(len(h), bool(hnum), dtype=bool)
        w0 = weighted((rank < 8).astype("f4") * avail)
        w1 = weighted((2.0 ** (-rank / 12.0) * (rank < 32) * avail).astype("f4"))
        wt = weighted((2.0 ** (-rank / 20.0) * typ * avail).astype("f4"))
        histix = top_without_self(sim, ~eq & avail)
        _, same_max, _ = top_without_self(sim, same & avail)
        p = catpos[sl]
        days = (timestamps[i] - when[p].astype("f8")) / 86400
        ctrl = np.column_stack(
            (
                okc,
                mags > 1.0e-5,
                good[:count],
                np.log1p(30 * mags),
                np.where(okc, np.log1p(counts[p]), 0),
                np.where(okc, np.log1p(days.clip(0, 100)), 0),
                c @ user[i],
                sim @ w1,
                sim.max(1),
                histix[1],
                same_max,
                eq.any(1),
                np.repeat(float(good[count:].sum()) / max(1, hnum), count),
                same.sum(1) / max(1, hnum),
            )
        )
        args = (same, eq, okc, okh, (w0, w1, wt), typ, user[i], sim, histix)
        true = measure(c, h, dct, dht, *args)
        fake = measure(c, h, dcf, dhf, *args)
        dest[sl] = np.column_stack([ctrl, true, fake])
        if i % 4500 == 0:
            print(split, i, len(n), round(monotonic() - tm, 2), flush=True)
    assert np.isfinite(dest).all()
    np.save(OUT / f"{split}-features.npy", dest)
    report = dict(
        counts={k: int(v) for k, v in cnt.items()},
        num_features=width,
        past_items_in_compact_buffer=len(past),
        changed_distance_quantiles=np.quantile(sample, [0.1, 0.5, 0.9]).tolist(),
        seconds=monotonic() - tm,
    )
    (OUT / f"{split}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(split, report, flush=True)


if __name__ == "__main__":
    import sys

    for s in sys.argv[1:] or ["val", "test"]:
        infer(s)
