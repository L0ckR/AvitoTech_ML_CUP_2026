"""Fit the residual only on early OOF feeds. Evaluate fixed dyads and complete official slates."""

import numpy as np
from scipy.optimize import minimize

from .features import HERE, DIRECT, GENERAL, INCREMENT
from ..stage import save
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, components, official_scorer

GRID = [0.0, 0.125, 0.25, 0.5, 1.0]
RIDGE = 0.10


def fit_readout(v, offset, y, feed, fit):
    x = v[fit].astype("f8")
    f = feed[fit]
    label = y[fit].astype("f8")
    off = offset[fit].astype("f8")
    st, n = components(f)
    target = label / np.repeat(np.add.reduceat(label, st), n)
    x -= np.repeat(np.add.reduceat(x, st, axis=0) / n[:, None], n, axis=0)
    scales = np.maximum(np.sqrt(np.mean(x * x, axis=0)), 0.015)
    x /= scales

    def loss(w):
        logits = off + x @ w
        logits -= np.repeat(np.maximum.reduceat(logits, st), n)
        e = np.exp(logits)
        s = np.add.reduceat(e, st)
        ce = (np.sum(np.log(s)) - target @ logits) / len(st)
        grad = (e / np.repeat(s, n) - target) / len(st)
        return ce + 0.5 * RIDGE * (w @ w), x.T @ grad + RIDGE * w

    opt = minimize(
        loss,
        np.zeros(len(scales)),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 150},
    )
    assert opt.success
    w = opt.x / scales
    return v @ w, dict(weights=w.tolist(), scales=scales.tolist(), steps=opt.nit)


def nearest_observed_choice(f, cat, y, b, supported):
    starts, n = components(f)
    aa = []
    bb = []
    for j, size in zip(starts, n):
        rows = j + np.flatnonzero(supported[j : j + size])
        for positive in rows[y[rows] > 0]:
            controls = rows[(y[rows] == 0) & (cat[rows] == cat[positive])]
            if len(controls):
                aa.append(positive)
                bb.append(controls[np.argmin(np.abs(b[positive].astype("f8") - b[controls]))])
    return np.array(aa), np.array(bb)


def diagnostic(feed, mask, margins):
    f = feed[mask]
    distinct, inv, counts = np.unique(f, return_inverse=True, return_counts=True)
    result = {}
    if not len(f):
        return dict(pairs=0, feeds=0)
    w = 1 / (len(counts) * counts[inv])
    for k, x in margins.items():
        a = x[mask]
        votes = (1.0 + np.sign(a)) * 0.5
        result[k] = dict(
            equal_feed_accuracy=float(w @ votes),
            pair_accuracy=float(votes.mean()),
            positive_wins=int((a > 0).sum()),
            negative_wins=int((a < 0).sum()),
            ties=int((a == 0).sum()),
        )
    return dict(pairs=len(f), feeds=len(distinct), models=result)


def main(source_only=False):
    location = DIRECT.with_name("direct-strict") if source_only else DIRECT
    prefix = "strict-" if source_only else ""
    d, base, old, meta = make_baseline()
    f, i, y, t, cal = (d[k] for k in ("f", "i", "y", "t", "prior"))
    st, n = components(f)
    assert (old[st].sum(), cal[st].sum()) == (5006, 2524)
    key = np.load(location / "keys.npy", mmap_mode="r")
    assert np.array_equal(key[:, 0], f) and np.array_equal(key[:, 1], i)
    g = np.load(location / "ordinary.npy", mmap_mode="r")
    supported = g[:, 0] > 0
    xx = {k: np.load(location / (k + ".npy"), mmap_mode="r") for k in ("real", "sham")}
    real, sham = xx.values()
    weights = {}
    dose = {}
    curve = {}
    judge = official_scorer()
    b = base.astype("f8")

    def calibration(k, offset, v):
        quality = [
            float(assess((offset[cal] + a * v[cal]).astype("f4"), f[cal], i[cal], y[cal])["ndcg"].mean())
            for a in GRID
        ]
        dose[k] = GRID[int(np.argmax(quality))]
        curve[k] = quality
        return dose[k]

    common, weights["ordinary"] = fit_readout(g, b, y, f, old)
    common_offset = b + calibration("ordinary", b, common) * common
    delta = {}
    for k, v in xx.items():
        delta[k], weights[k] = fit_readout(v, common_offset, y, f, old)
        calibration(k, common_offset, delta[k])
    transferred = sham @ np.asarray(weights["real"]["weights"])
    score = dict(
        base=b,
        ordinary=common_offset,
        real=common_offset + dose["real"] * delta["real"],
        sham=common_offset + dose["sham"] * delta["sham"],
        sham_real_weight=common_offset + dose["real"] * transferred,
        real_unit=common_offset + delta["real"],
        sham_unit=common_offset + delta["sham"],
        sham_real_weight_unit=common_offset + transferred,
    )
    assert all(np.array_equal(s[~supported], b[~supported]) for s in score.values())
    save(
        HERE / (prefix + "frozen.json"),
        dict(
            fit_feeds=int(old[st].sum()),
            prior_feeds=int(cal[st].sum()),
            ridge=RIDGE,
            grid=GRID,
            dose=dose,
            cal_full_ndcg=curve,
            weights=weights,
            prior_hash=meta["prior_sha256"],
        ),
    )
    aa, bb = nearest_observed_choice(f, key[:, 2], y, b, supported)
    assert (
        np.all(key[aa, 2] == key[bb, 2])
        and np.all(f[aa] == f[bb])
        and np.all(y[aa] == 1)
        and np.all(y[bb] == 0)
    )
    raw_real = real[:, 0] + g[:, 11]
    raw_sham = sham[:, 0] + g[:, 11]
    fixed = dict(
        base=b,
        maximum_real=raw_real,
        maximum_sham=raw_sham,
        maximum_known=g[:, 7],
        maximum_center=g[:, 11],
        real_minus_center=real[:, 0],
        sham_minus_center=sham[:, 0],
        real_excess_over_known=real[:, 4],
        specific_readout=delta["real"],
        specific_readout_shuffled=transferred,
        full_readout=score["real"],
        counterfactual_full_readout=score["sham_real_weight"],
    )
    margins = {k: v[aa].astype("f8") - v[bb] for k, v in fixed.items()}
    report = {}
    for wave, m in [
        ("fit", old),
        ("prior", cal),
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        on = m[aa]
        sf = f[m]
        sy = y[m]
        outputs = {
            k: assess(v[m].astype("f4"), sf, i[m], sy, judge if k in ("base", "real") else None)
            for k, v in score.items()
        }
        comparisons = (
            [(k, "base") for k in score if k != "base"]
            + [("real", k) for k in ["ordinary", "sham", "sham_real_weight"]]
            + [("real_unit", k) for k in ["ordinary", "sham_unit", "sham_real_weight_unit"]]
        )
        decisions = {u + "_vs_" + v: compare(outputs[u], outputs[v], sy) for u, v in comparisons}
        subsets = dict(
            all=on,
            base_gap_at_most_0_25=on & (np.abs(margins["base"]) <= 0.25),
            real_vs_sham_opposite_max=on & (margins["maximum_real"] * margins["maximum_sham"] < 0),
            real_vs_sham_opposite_readout=on
            & (margins["specific_readout"] * margins["specific_readout_shuffled"] < 0),
            actual_full_score_disagrees=on
            & (margins["full_readout"] * margins["counterfactual_full_readout"] < 0),
        )
        pairs = {k: diagnostic(f[aa], z, margins) for k, z in subsets.items()}
        eligible = m & supported
        support_feeds = np.unique(f[eligible])
        pg = np.unique(f[eligible & (y > 0)])
        lens = components(sf)[1]
        assert len(outputs["base"]["ndcg"]) == len(lens)
        report[wave] = dict(
            feeds=len(lens),
            candidates=int(m.sum()),
            positives=int(y[m].sum()),
            supported_feeds=len(support_feeds),
            supported_candidate_rows=int(eligible.sum()),
            supported_positives=int(y[eligible].sum()),
            feeds_with_supported_positive=len(pg),
            base_full_ndcg=float(outputs["base"]["ndcg"].mean()),
            mean_abs_base_gap=float(np.mean(np.abs(margins["base"][on]))),
            effects=decisions,
            observed_choice=pairs,
        )
        print(
            wave,
            len(support_feeds),
            decisions["real_vs_base"],
            pairs["real_vs_sham_opposite_max"].get("models", {}).get("maximum_real"),
            flush=True,
        )
    save(
        HERE / (prefix + "results.json"),
        dict(features={"shared": GENERAL, "incremental": INCREMENT}, public=0.3727161009, waves=report),
    )


if __name__ == "__main__":
    main()
