"""Recover the relative order of exact listing IDs within an observed f5 boundary."""

import numpy as np
from scipy.stats import rankdata

from .census import WORK, save
from ...catalog_comparisons.agent.pilot import learn, moved_slots
from ...historical_item_attributes.profile import WORK as SOURCE
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import (
    FIT_END,
    TUNE_END,
    assess,
    compare,
    components,
    digest,
    official_scorer,
)

LOW, HIGH = np.float32(1 / 62), np.float32(61 / 62)
GRID = (0.0, 0.25, 0.5, 1.0)


def groups(f, cat, x, counts, pseudo=False, extended=False, ignore_degree=False):
    sides = np.zeros(len(f), "i4")
    if pseudo:
        sides[(x > LOW) & (x <= 0.2)] = 1
        sides[(x >= 0.8) & (x < HIGH)] = 2
    else:
        sides[x == LOW] = 1
        sides[x == HIGH] = 2
    degree = np.select([counts == 1, counts < 4, counts < 8], [0, 1, 2], default=3)
    if ignore_degree:
        degree = np.zeros(len(counts), dtype="i4")
    take = np.flatnonzero((sides > 0) & (counts >= (1 if extended else 2)))
    key = ((f[take].astype("i8") * 128 + cat[take]) * 3 + sides[take]) * 4 + degree[take]
    sort = np.argsort(key, kind="stable")
    seq = take[sort]
    st, n = components(key[sort])
    eligible = [seq[j : j + k] for j, k in zip(st, n) if k >= 2]
    return eligible, sides


def mapping(data, extended):
    if extended:
        src = WORK / "full-f5.npz"
        p = np.load(src)
        ids = p["ids"]
        j = np.searchsorted(ids, data["item"]).clip(max=len(ids) - 1)
        found = ids[j] == data["item"]
        n = np.where(found, p["degree"][j], 0)
        return (
            n,
            p["attr"][j],
            dict(source_sha256=digest(src), source_unique_listings=len(ids), cut=1790024448),
        )
    src = SOURCE / "attributes.npz"
    p = np.load(src)
    ids = p["ids"]
    j = np.searchsorted(ids, data["item"]).clip(max=len(ids) - 1)
    assert int(p["full_date_bound"]) == 1789603200
    found = ids[j] == data["item"]
    n = np.where(found, p["degree"][j], 0)
    return (
        n,
        p["attr"][j, 2],
        dict(
            source_sha256=digest(src),
            source_donors=int(p["donors"]),
            source_unique_listings=len(ids),
            cut=int(p["full_date_bound"]),
        ),
    )


def counterfactual(rows, attr, seed):
    out = attr.copy()
    rng = np.random.default_rng(seed)
    for q in rows:
        out[q] = attr[rng.permutation(q)]
    return out


def replay_proxy(rows, x, f, t, attr, sham, cal, train):
    stats = np.zeros((len(np.unique(f)), 5), "f8")
    ids = np.unique(f)
    fi = np.searchsorted(ids, f)
    for q in rows:
        a, k = np.triu_indices(len(q), k=1)
        a, b = q[a], q[k]
        gold = np.sign(x[a] - x[b])
        ok = gold != 0
        if not ok.any():
            continue
        true = gold[ok]
        for col, arr in enumerate([attr, sham]):
            score = np.sign(arr[a[ok]] - arr[b[ok]])
            stats[fi[q[0]], col] += np.sum((true == score).astype(float) + 0.5 * (score == 0))
            stats[fi[q[0]], 3 + col] += np.sum(score == 0)
        stats[fi[q[0]], 2] += ok.sum()
    st, n = components(f)
    masks = {
        "fit": train[st],
        "prior": cal[st],
        "early": (t[st] > FIT_END) & (t[st] <= TUNE_END),
        "late": t[st] > TUNE_END,
    }
    out = {}
    for k, m in masks.items():
        v = stats[m & (stats[:, 2] > 0)]
        w = v[:, 2]
        out[k] = dict(
            eligible_feeds=len(v),
            comparable_pairs=int(w.sum()),
            per_feed_agreement_real=float(np.mean(v[:, 0] / w)),
            per_feed_agreement_sham=float(np.mean(v[:, 1] / w)),
            pair_agreement_real=float(v[:, 0].sum() / w.sum()),
            pair_agreement_sham=float(v[:, 1].sum() / w.sum()),
            real_ties=int(v[:, 3].sum()),
            sham_ties=int(v[:, 4].sum()),
        )
    return out


def columns(rows, side, hist):
    x = np.zeros((len(side), 4), "f4")
    for q in rows:
        v = hist[q]
        r = (rankdata(v, method="average") - 0.5) / len(q) - 0.5
        k = (side[q[0]] - 1) * 2
        x[q, k] = r
        x[q, k + 1] = v - v.mean()
    return x


def pair_choice(f, m, margins):
    n = int(m.sum())
    u, idx, c = np.unique(f[m], return_inverse=True, return_counts=True)
    if not n:
        return {"pairs": 0, "feeds": 0}
    w = 1 / (len(u) * c[idx])
    return dict(
        pairs=n,
        feeds=len(u),
        models={
            k: dict(
                equal_feed=float(w @ ((np.sign(v[m]) + 1) / 2)),
                wins=int((v[m] > 0).sum()),
                losses=int((v[m] < 0).sum()),
                ties=int((v[m] == 0).sum()),
            )
            for k, v in margins.items()
        },
    )


def main(extended=False):
    prefix = "full-plateau" if extended else "plateau"
    p = np.load(WORK / "numeric.npz")
    d, base, old, meta = make_baseline()
    f, i, y, t, cal = (d[k] for k in ["f", "i", "y", "t", "prior"])
    assert np.array_equal(p["feed"], f) and np.array_equal(p["item"], i)
    src, attr, summary = mapping(p, extended)
    cat = p["cat"]
    x = p["raw"][:, 4]
    rows, side = groups(f, cat, x, src, extended=extended)
    proxyrows, _ = groups(f, cat, x, src, True, extended=extended)
    unlimited, unused = groups(f, cat, x, np.full(len(x), 4), ignore_degree=True)
    fullgroup = np.arange(len(f))
    for q in unlimited:
        fullgroup[q] = q[0]
    sham = counterfactual(rows, attr, 731557)
    proxy_sham = counterfactual(proxyrows, attr, 731558)
    proxy = replay_proxy(proxyrows, x, f, t, attr, proxy_sham, cal, old)
    group = np.arange(len(f))
    support = np.zeros(len(f), bool)
    a = []
    b = []
    for q in rows:
        group[q] = q[0]
        support[q] = True
        pos = q[y[q] > 0]
        neg = q[y[q] == 0]
        if len(pos) and len(neg):
            a.extend(np.repeat(pos, len(neg)))
            b.extend(np.tile(neg, len(pos)))
    a, b = np.array(a), np.array(b)
    assert np.all(f[a] == f[b]) and np.all(group[a] == group[b])
    xx = columns(rows, side, attr)
    null = columns(rows, side, sham)
    shared = np.log1p(src).astype("f4")[:, None]
    pairfit = old[a]
    aa = a[pairfit]
    bb = b[pairfit]
    ff, ix, ct = np.unique(f[aa], return_inverse=True, return_counts=True)
    wt = 1 / (len(ff) * ct[ix])
    params = {}
    delta = {}
    dose = {}
    curve = {}

    def fit(k, v, off):
        params[k] = learn(v.astype("f8"), off, aa, bb, wt)
        return v @ params[k]

    def calibrate(k, c, z):
        curve[k] = [
            float(
                assess(
                    moved_slots(group[cal], base[cal], i[cal], (c + alpha * z)[cal]), f[cal], i[cal], y[cal]
                )["ndcg"].mean()
            )
            for alpha in GRID
        ]
        dose[k] = GRID[int(np.argmax(curve[k]))]
        return dose[k]

    general = fit("shared", shared, base)
    common = calibrate("shared", 0, general) * general
    for k, v in [("real", xx), ("sham", null)]:
        delta[k] = fit(k, v, base.astype("f8") + common)
        calibrate(k, common, delta[k])
    same = null @ params["real"]
    allarms = {
        "base": np.zeros(len(base)),
        "shared": common,
        "real": common + dose["real"] * delta["real"],
        "sham": common + dose["sham"] * delta["sham"],
        "matched_sham": common + dose["real"] * same,
        "real_unit": common + delta["real"],
        "sham_unit": common + delta["sham"],
        "matched_sham_unit": common + same,
    }
    frozen = dict(
        source=summary,
        coefficients={k: z.tolist() for k, z in params.items()},
        calibration=curve,
        alpha=dose,
        fit_contrast_pairs=len(aa),
        fit_contrast_feeds=len(ff),
        baseline_sha=meta["prior_sha256"],
    )
    save(prefix + "-frozen", frozen)
    judge = official_scorer()
    report = {}
    mrg = {
        k: z[a].astype("f8") - z[b]
        for k, z in {
            "historical": attr,
            "sham": sham,
            "base": base,
            "specific_fit": delta["real"],
            "specific_same_weights_sham": same,
        }.items()
    }
    for wave, m in [
        ("fit", old),
        ("prior", cal),
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        o = {
            k: assess(
                moved_slots(group[m], base[m], i[m], z[m]),
                f[m],
                i[m],
                y[m],
                judge if k in ("base", "real") else None,
            )
            for k, z in allarms.items()
        }
        ceiling = moved_slots(group[m], base[m], i[m], 100 * y[m].astype("f8"))
        top = assess(ceiling, f[m], i[m], y[m])
        eligible = support & m
        pairs = m[a]
        comparisons = (
            [(k, "base") for k in allarms if k != "base"]
            + [("real", k) for k in ("shared", "sham", "matched_sham")]
            + [("real_unit", "matched_sham_unit")]
        )
        s = {k + "_vs_" + j: compare(o[k], o[j], y[m]) for k, j in comparisons}
        fulloracle = assess(
            moved_slots(fullgroup[m], base[m], i[m], 100 * y[m].astype("f8")), f[m], i[m], y[m]
        )
        unlimited_d = float((fulloracle["ndcg"] - o["base"]["ndcg"]).mean())
        report[wave] = dict(
            uncapped_oracle_assuming_every_ID_available=unlimited_d,
            plateau_rows=int(((side > 0) & m).sum()),
            plateau_positives=int(y[(side > 0) & m].sum()),
            covered_rows=int(eligible.sum()),
            covered_positives=int(y[eligible].sum()),
            eligible_feeds=len(np.unique(f[eligible])),
            actual_unequal_source_pairs=int((pairs & (attr[a] != attr[b])).sum()),
            effects=s,
            oracle_delta=float((top["ndcg"] - o["base"]["ndcg"]).mean()),
            observed=pair_choice(f[a], pairs, mrg),
            opposite_historical_vs_sham=pair_choice(f[a], pairs & (mrg["historical"] * mrg["sham"] < 0), mrg),
        )
        print(
            wave,
            report[wave]["covered_positives"],
            report[wave]["oracle_delta"],
            s["real_vs_base"]["delta"],
            flush=True,
        )
    save(prefix, dict(proxy=proxy, waves=report))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
