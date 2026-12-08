"""Estimate personal attribute tastes from source-only listing profiles in distinct older interactions."""

import argparse
import json

import numba as nb
import numpy as np
import polars as pl
from experiments.target_040.dec04_signal.semantic import bank
from experiments.target_040.dec04_signal.competition import FLAT, load, normalized
from .catalog import OUT, age, DAY
from .region import informative

ATTR = ("age", "previous_engagement", "prior_audience_f1", "prior_audience_f2")
NAMES = tuple(
    f"{mode}_{a}"
    for mode in ("observed_close", "observed_density", "filled_close", "filled_density")
    for a in ATTR
) + (
    "f5_change",
    "f1_audience_gap",
    "f2_audience_gap",
    "catalog_frequency",
    "region_all",
    "region_same_category",
    "region_recent",
    "region_against_current_f2",
)
K = 32
B = 14


def catvec(e, cat):
    x = np.zeros((len(e), 128 + 54), "f4")
    x[:, :128] = e
    x[np.arange(len(e)), 128 + cat.astype("i8")] = 1.0
    return x


def cold():
    ids = np.load(OUT / "source-feed-indices.npy")
    f = pl.read_parquet(FLAT / "train/feeds.parquet")[ids]
    n = f["M"].to_numpy()
    off = f["cand_off"].to_numpy()
    rng = np.random.default_rng(20261205)
    rows = np.r_[off + rng.integers(n), off + rng.integers(n)]
    keys = np.load(OUT / "item-ids.npy", mmap_mode="r")
    props = np.load(OUT / "properties.npy", mmap_mode="r")
    reg = np.load(OUT / "region-id.npy", mmap_mode="r")
    ii = load("train", "cand_item_id")[rows]
    ei = load("train", "cand_emb_idx")[rows]
    rows = rows[ei >= 0]
    ii = ii[ei >= 0]
    ei = ei[ei >= 0]
    _, first = np.unique(ii, return_index=True)
    rows, ii, ei = rows[first], ii[first], ei[first]
    loc = np.searchsorted(keys, ii)
    cat = load("train", "cand_category_id")[rows]
    emb = bank("train")
    x = catvec(normalized(emb[ei]), cat)
    p = props[loc]
    y = np.column_stack(
        [np.log1p(np.clip(-p[:, 0], 0, 3650)) / 8.0, p[:, 2], p[:, 3], p[:, 4]]
    ).astype("f4")
    tr = (ii.astype("u8") * np.uint64(0x9E3779B185EBCA87) >> np.uint64(32)) % 5 != 0
    label = reg[loc]
    try_r = label >= 0
    top = np.argsort(np.bincount(label[try_r & tr]))[-K:]
    lut = np.full(int(reg.max()) + 1, K, "i4")
    lut[top] = np.arange(K)
    mapped = np.where(try_r, lut[np.maximum(label, 0)], K)

    def fitted(features, target, mask):
        xx = features[mask]
        gram = xx.T @ xx
        cross = xx.T @ target[mask]
        return np.linalg.solve(
            gram + 0.00012 * len(xx) * np.eye(len(gram)), cross
        ).astype("f4")

    wp = fitted(x, y, tr)
    rt = np.zeros((len(x), K + 1), "f4")
    rt[np.arange(len(x)), mapped] = 1.0
    wr = fitted(x, rt, tr & try_r)
    ho = ~tr & try_r
    scores = x[ho] @ wr
    pred = scores.argmax(1)
    conf = scores.max(1)
    screen = {}
    threshold = 2.0
    for cut in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
        choose = (conf >= cut) & (pred < K)
        accuracy = (
            float((pred[choose] == mapped[ho][choose]).mean()) if choose.any() else 0.0
        )
        screen[cut] = dict(covered=int(choose.sum()), precision=accuracy)
        if threshold == 2.0 and choose.sum() >= 300 and accuracy >= 0.65:
            threshold = cut
    out = x[~tr] @ wp
    baseline = []
    for j in range(4):
        mean = np.bincount(cat[tr], weights=y[tr, j], minlength=54) / np.maximum(
            np.bincount(cat[tr], minlength=54), 1
        )
        baseline.append(
            float(
                1
                - np.mean((y[~tr, j] - out[:, j]) ** 2)
                / np.mean((y[~tr, j] - mean[cat[~tr]]) ** 2)
            )
        )
    np.savez(OUT / "cold.npz", numeric=wp, region=wr, top=top, threshold=threshold)
    rep = {
        "sampled_distinct_items": len(ii),
        "training_items": int(tr.sum()),
        "held_items": int((~tr).sum()),
        "region_known_held_items": int(ho.sum()),
        "precision_threshold": threshold,
        "screen": screen,
        "numeric_r2_vs_category_mean": dict(zip(ATTR, baseline, strict=True)),
    }
    (OUT / "cold.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("cold", rep, flush=True)


def mapids(raw, keys):
    m = np.searchsorted(keys, raw)
    return np.where(
        (m < len(keys)) & (keys[np.minimum(m, len(keys) - 1)] == raw), m, -1
    ).astype("i4")


def warm_or_cold(split, idx, cat, item, models, keys, catprops, regions):
    where = mapids(item, keys)
    good = where >= 0
    catalog = np.zeros((len(idx), 4), "f4")
    q = catprops[where[good]]
    catalog[good] = np.column_stack(
        [np.log1p(np.clip(-q[:, 0], 0, 3650)) / 8.0, q[:, 2], q[:, 3], q[:, 4]]
    )
    region = np.full(len(idx), -1, "i4")
    region[good] = regions[where[good]]
    valid = (idx >= 0) & ((~good) | (region < 0))
    emb = bank(split)
    rows = np.flatnonzero(valid)
    for i in range(0, len(rows), 24576):
        r = rows[i : i + 24576]
        x = catvec(normalized(emb[idx[r]]), cat[r])
        absent = ~good[r]
        if absent.any():
            catalog[r[absent]] = x[absent] @ models["numeric"]
        if models["threshold"] < 1:
            raw = x @ models["region"]
            pick = raw.argmax(1)
            use = (region[r] < 0) & (raw.max(1) >= models["threshold"]) & (pick < K)
            region[r[use]] = models["top"][pick[use]]
    return catalog, good, valid | good, region, where


@nb.njit
def profile(
    hitem,
    hcat,
    hprop,
    hwarm,
    hknown,
    hreg,
    hevent,
    hoff,
    hn,
    ccat,
    cprop,
    cold3,
    creg,
    cf2,
    out,
    co,
    n,
    times,
    source_time,
):
    for f in range(len(n)):
        usedids = np.empty(128, np.int32)
        used = 0
        # The second set backs off to a content estimate at reduced weight.
        numer = np.zeros((2, 55, 4), np.float64)
        total = np.zeros((2, 55), np.float64)
        hist = np.zeros((2, 55, 4, B), np.float64)
        cand = np.zeros((55, 4, B), np.float64)
        cn = np.zeros(55, np.float64)
        rglobal = np.zeros(3072, np.float64)
        rrec = np.zeros(3072, np.float64)
        rcats = np.zeros((54, 3072), np.float32)
        cattot = np.zeros(54, np.float64)
        rsum = 0.0
        recent_tot = 0.0
        delta = (times[f] - source_time) / DAY
        for k in range(min(hn[f], 128)):
            h = hoff[f] + k
            iid = hitem[h]
            seen = False
            for pp in range(used):
                if usedids[pp] == iid:
                    seen = True
                    break
            if seen:
                continue
            usedids[used] = iid
            used += 1
            cat = hcat[h]
            w = (1.0 if hevent[h] == 1 else 1.8) / np.sqrt(1.0 + k / 3.0)
            rr = hreg[h]
            if rr >= 0:
                rglobal[rr] += w
                rrec[rr] += w * np.exp(-k / 10.0)
                rsum += w
                recent_tot += w * np.exp(-k / 10.0)
                rcats[cat, rr] += w
                cattot[cat] += w
            if not hknown[h]:
                continue
            for arm in range(2):
                if arm == 0 and not hwarm[h]:
                    continue
                ww = w * (1.0 if hwarm[h] else 0.3)
                for which in range(2):
                    c = cat if which == 0 else 54
                    total[arm, c] += ww
                    for j in range(4):
                        p = hprop[h, j]
                        if j == 0:
                            p = (
                                np.log1p(np.expm1(min(max(p, 0.0), 1.0) * 8.0) + delta)
                                / 8.0
                            )
                        p = min(max(p, 0.0), 0.9999)
                        numer[arm, c, j] += ww * p
                        hist[arm, c, j, int(p * B)] += ww
        for r in range(co[f], co[f] + n[f]):
            c = ccat[r]
            for which in range(2):
                k = c if which == 0 else 54
                cn[k] += 1
                for j in range(4):
                    p = min(max(cprop[r, j], 0.0), 0.99999)
                    cand[k, j, int(p * B)] += 1
        for r in range(co[f], co[f] + n[f]):
            cat = ccat[r]
            for arm in range(2):
                mass = total[arm, cat]
                glob = total[arm, 54]
                if glob <= 0.0:
                    continue
                lam = mass / (mass + 4.0)
                for j in range(4):
                    p = min(max(cprop[r, j], 0.0), 0.99999)
                    q = int(p * B)
                    mu = (
                        lam * numer[arm, cat, j] / max(mass, 1e-8)
                        + (1 - lam) * numer[arm, 54, j] / glob
                    )
                    hr = 0.0
                    gr = 0.0
                    base = 0.0
                    for k in range(max(q - 2, 0), min(q + 3, B)):
                        w = 3.0 - abs(q - k)
                        hr += w * hist[arm, cat, j, k]
                        gr += w * hist[arm, 54, j, k]
                        base += w * cand[cat, j, k]
                    rr = (hr + 2.0 * gr / glob) / (mass + 2.0)
                    local = (base + 1.0) / (cn[cat] + 2.0)
                    out[r, arm * 8 + j] = -abs(p - mu) * glob / (glob + 3.0)
                    out[r, arm * 8 + 4 + j] = (
                        np.log((rr + 0.1) / (local + 0.1)) * glob / (glob + 3.0)
                    )
            rr = creg[r]
            if rr >= 0:
                share = rglobal[rr] / max(rsum, 1.0)
                local = (rcats[cat, rr] + 3.0 * share) / (cattot[cat] + 3.0)
                out[r, 20] = np.log1p(30 * share)
                out[r, 21] = np.log1p(30 * local)
                out[r, 22] = np.log1p(30 * rrec[rr] / max(recent_tot, 1.0))
                out[r, 23] = out[r, 20] * (1.0 - cf2[r])
            out[r, 16:20] = cold3[r]


@nb.njit
def fill_slate_regions(areas, f2, off, n):
    for f in range(len(n)):
        a = off[f]
        order = np.argsort(f2[a : a + n[f]])
        i = 0
        while i < len(order):
            j = i + 1
            v = f2[a + order[i]]
            while j < len(order) and f2[a + order[j]] == v:
                j += 1
            if j - i >= 2 and informative(v):
                winner = -1
                tally = 0
                for p in range(i, j):
                    rr = areas[a + order[p]]
                    if rr < 0:
                        continue
                    if tally == 0:
                        winner = rr
                        tally = 1
                    elif winner == rr:
                        tally += 1
                    else:
                        tally -= 1
                agree = 0
                bad = 0
                for p in range(i, j):
                    rr = areas[a + order[p]]
                    if rr == winner:
                        agree += 1
                    elif rr >= 0:
                        bad += 1
                if winner >= 0 and agree >= 2 * bad:
                    for p in range(i, j):
                        rr = a + order[p]
                        if areas[rr] < 0:
                            areas[rr] = winner
            i = j


def infer(split):
    f = pl.read_parquet(FLAT / split / "feeds.parquet")
    co, n, ho, nh, ts = [
        f[k].to_numpy() for k in ("cand_off", "M", "hist_off", "H", "timestamp")
    ]
    q = np.load(OUT / "cold.npz")
    model = dict(q)
    c = np.load(OUT / "constants.npz")
    region = np.load(OUT / "region-id.npy", mmap_mode="r")
    props = np.load(OUT / "properties.npy", mmap_mode="r")
    keys = np.load(OUT / "item-ids.npy", mmap_mode="r")
    ids, ci, cc, hi, he, hc, ev = [
        load(split, v)
        for v in (
            "cand_item_id",
            "cand_emb_idx",
            "cand_category_id",
            "hist_item_id",
            "hist_emb_idx",
            "hist_category_id",
            "hist_event_type",
        )
    ]
    hp, hknown, hall, hr, _ = warm_or_cold(
        split, he, hc, hi, model, keys, props, region
    )
    cp, known, _, cr, where = warm_or_cold(
        split, ci, cc, ids, model, keys, props, region
    )
    f1, f2, f4, f5 = [load(split, "cand_f" + str(j)) for j in (1, 2, 4, 5)]
    direct_region = float((cr >= 0).mean())
    fill_slate_regions(cr, f2, co, n)
    np.save(OUT / f"{split}-candidate-regions.npy", cr)
    side = np.zeros((len(ci), 4), "f4")
    side[:, 0] = f5 - cp[:, 1]
    side[:, 1] = f1 - cp[:, 2]
    side[:, 2] = f2 - cp[:, 3]
    counts = np.load(OUT / "item-count.npy", mmap_mode="r")
    side[known, 3] = np.log1p(counts[where[known]])
    cp[:, 0] = np.log1p(np.clip(age(f4, c["f4_knots"]), 0, 3650)) / 8.0
    cp[:, 1] = f5
    pred = np.lib.format.open_memmap(
        OUT / f"{split}-features.temp.npy",
        mode="w+",
        dtype="f4",
        shape=(len(ci), len(NAMES)),
    )
    profile(
        hi,
        hc,
        hp,
        hknown,
        hall,
        hr,
        ev,
        ho,
        nh,
        cc,
        cp,
        side,
        cr,
        f2,
        pred,
        co,
        n,
        ts,
        c["t0"].item(),
    )
    assert np.isfinite(pred).all()
    pred.flush()
    del pred
    (OUT / f"{split}-features.temp.npy").replace(OUT / f"{split}-features.npy")
    idx = np.minimum(nh, 128)
    joined = np.repeat(ho - (idx.cumsum() - idx), idx) + np.arange(idx.sum())
    rep = dict(
        feeds=len(n),
        rows=len(ci),
        hist_events=len(hi),
        catalog_history_rate=float(hknown.mean()),
        within_first128_history_rate=float(hknown[joined].mean()),
        history_with_cold=float(hall[joined].mean()),
        hist_region_rate=float((hr[joined] >= 0).mean()),
        candidate_catalog_rate=float(known.mean()),
        cand_region_direct_or_content=direct_region,
        cand_region_after_request_groups=float((cr >= 0).mean()),
        features=NAMES,
    )
    (OUT / f"{split}-coverage.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(rep, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", nargs="+", choices=["cold", "val", "test"])
    for s in p.parse_args().stage:
        cold() if s == "cold" else infer(s)
