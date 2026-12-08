"""Fit the relative weights of four out-of-buyer FDX teachers from earlier source clicks."""
import json

import numpy as np
from avito_ranker.data.flatten import read_feeds
from avito_ranker.metrics import ndcg_per_feed
from scipy.optimize import minimize
from scipy.special import softmax

from ..dec04_readout.ridge import zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import NATIVE, anchor, teacher_members, teacher_scores
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_soft_targets.extra import extra_split, _blocks
from ..fdx_pilot import blend

DEST = NATIVE.parent / "dec05_teacher_gate"
DIST = NATIVE / "distilled"
NATIVE_IDS = [0, 1, 2, 5]
E125_IDS = [3, 4]
BASE_WEIGHTS = np.array([1., 1., 1., .75, .75, 1.]) / 5.5


def source():
    ids = np.load(DIST / "source-fidx.npy")
    meta = read_feeds("train")[ids]
    recv = json.loads((DIST / "teachers.json").read_text())
    canonical = json.loads((DIST / "soft-target-validation.json").read_text())
    with np.load(NATIVE / "panel-context-gaps.npz") as p, np.load(NATIVE / "panel-density160.npz") as q:
        np.testing.assert_array_equal(p["roster"], q["roster"])
        roster = p["roster"]
        rows = np.searchsorted(roster, ids)
        np.testing.assert_array_equal(roster[rows], ids)
        known = np.union1d(np.union1d(p["uniform"], p["adapted"]), q["adapted"])
        fresh = ~np.isin(rows, known)
        prob = p["prob"][rows]
    if fresh.sum() != recv["fresh_feeds"]:
        raise ValueError("Wrong set of unseen native-teacher feeds")
    roles, audit = extra_split(*[meta[k].to_numpy() for k in ("user_id", "feed_id", "timestamp")],
                               prob, eligible=fresh)
    if audit != canonical["split"]:
        raise ValueError("Source calibration differs from the original split")
    sizes = meta["M"].to_numpy().astype("i8")
    offsets = sizes.cumsum()-sizes
    raw_offsets = meta["cand_off"].to_numpy()
    members = recv["aggregation"]["members"]
    if members != ["exam", "uniform", "density", "e125", "e125_covis", "native_covis"]:
        raise ValueError("Unexpected teachers")
    raw = [np.load(DIST / f"{m}-{recv['fidx'][:12]}-{recv[m][:12]}.npy", mmap_mode="r") for m in members]
    selected = np.flatnonzero(roles >= 0)
    gather = [[] for _ in raw]
    targets = []
    labels = np.load(blend.FLAT / "train/cand_target.npy", mmap_mode="r")
    for f, n, g, lo, r in _blocks(selected, sizes, offsets, 512):
        for arr, parts in zip(raw, gather):
            parts.append(arr[r])
        targets.append(labels[raw_offsets[f][g] + np.arange(len(g)) - lo[g]])
    return (meta[selected], [np.concatenate(a) for a in gather], np.concatenate(targets),
            roles[selected], prob[selected], canonical)


def inputs(meta, raw, temperature):
    n = meta["M"].to_numpy().astype("i8")
    off = n.cumsum()-n
    g = np.repeat(np.arange(len(n)), n)
    probs = np.empty((n.sum(), len(raw)), dtype="f4")
    features = []
    for f, m, gg, oo, rr in _blocks(np.arange(len(n)), n, off, 384):
        values = np.column_stack([a[rr] for a in raw]).astype("f8") / temperature
        p = np.exp(values - np.maximum.reduceat(values, oo, axis=0)[gg])
        p /= np.add.reduceat(p, oo, axis=0)[gg]
        probs[rr] = p
        nat = p[:, NATIVE_IDS]
        ent = -np.add.reduceat(nat*np.log(nat.clip(1e-30)), oo, axis=0)
        # All gate inputs must also be available on a shuffled, unlabeled test slate.
        center = nat.mean(axis=1)
        ent_mean = -np.add.reduceat(center*np.log(center.clip(1e-30)), oo)
        js = ent_mean-ent.mean(axis=1)
        cov = np.c_[np.log1p(m), np.log1p(meta["H"].to_numpy()[f]), ent/np.log(m[:, None].clip(2)), js]
        features.append(cov)
    return probs, np.vstack(features), n, off, g


def weights(x, coef):
    w = np.empty((len(x), 6))
    w[:, NATIVE_IDS] = (4/5.5) * softmax(x @ coef, axis=1)
    w[:, E125_IDS] = .75/5.5
    return w


def fit(p, x, y, g, off, role, classes):
    clicked = (y > 0) & (role[g] == 0)
    feeds = g[clicked]
    pp = p[clicked].astype("f8")
    cc = np.add.reduceat(y.astype("i8"), off)
    counts = np.bincount(classes[role == 0], minlength=3)
    mass = 1. / (3*counts[classes[feeds]]*cc[feeds])
    assert abs(mass.sum() - 1) < 1e-6
    def objective(flat):
        b = flat.reshape(x.shape[1], 4)
        w = weights(x, b)
        ww = w[feeds]
        total = (ww*pp).sum(1).clip(1e-30)
        local = pp[:, NATIVE_IDS] * ww[:, NATIVE_IDS] / total[:, None]
        grad = x[feeds].T @ (mass[:, None]*(ww[:, NATIVE_IDS]*(5.5/4)*local.sum(1, keepdims=True)-local))
        penalty = np.full((len(b), 1), .025)
        penalty[0] = .008
        return -mass@np.log(total) + .5*(penalty*b*b).sum(), (grad+penalty*b).ravel()
    opt = minimize(objective, np.zeros(x.shape[1]*4), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-12, "gtol": 2e-6, "maxiter": 70})
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x.reshape(-1,4)


def predict(p, x, g, coefs):
    result = {"original": np.log((p @ BASE_WEIGHTS).clip(1e-30)).astype("f4")}
    for name, coef in coefs.items():
        w = weights(x[:, :len(coef)], coef)
        score = np.empty(len(g), "f4")
        for lo in range(0, len(g), 65536):
            sl = slice(lo, lo+65536)
            score[sl] = np.log((p[sl]*w[g[sl]]).sum(1).clip(1e-30))
        result[name] = score
    return result


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    data, raw, y, role, prob, canonical = source()
    temp = canonical["recipe"]["temperature"]
    p, cov, n, off, g = inputs(data, raw, temp)
    del raw
    early, late = role == 0, role == 1
    mean, std = cov[early].mean(0), cov[early].std(0).clip(1e-4)
    def design(arr):
        return np.c_[np.ones(len(arr)), ((arr-mean)/std).clip(-4, 4)]
    x = design(cov)
    classes = np.digitize(prob, [.25, .80])
    coefs = {tag: fit(p, x[:, :width], y, g, off, role, classes)
             for tag, width in [("constant", 1), ("context", x.shape[1])]}
    results = dict(temperature=temp, native_weights_only=True, source_calibration=canonical["split"],
                   source_control={}, official={}, coefs={k: v.tolist() for k, v in coefs.items()},
                   feature_mean=mean.tolist(), feature_std=std.tolist())
    pred = predict(p, x, g, coefs)
    for tag, s in pred.items():
        k = np.add.reduceat(y.astype("i4"), off).clip(1)
        loss = np.add.reduceat(-s*y, off) / k
        per = ndcg_per_feed(s, y, off, n)
        results["source_control"][tag] = {
            key: dict(ndcg=float(per[m].mean()), nll=float(loss[m].mean()), feeds=int(m.sum()))
            for key, m in [("all", late), ("high_random", late & (classes==2))]}
    np.testing.assert_allclose(results["source_control"]["original"]["all"]["nll"],
                               canonical["waves"]["control"]["all"]["methods"]["raw_prob"]["nll"], atol=1e-6)
    print("Source control", results["source_control"], flush=True)
    del p, pred
    val, vg, labels, test, test_keys, masks, clean = split_data()
    trials = {}
    for split, table in [("val", val), ("test", test)]:
        raw = teacher_members(split)
        p, cov, n, off, g = inputs(table, raw, temp)
        forecasts = predict(p, design(cov), g, coefs)
        for tag in forecasts:
            forecasts[tag] = zscore(forecasts[tag], n)
        np.testing.assert_allclose(forecasts["original"], teacher_scores(split, n), rtol=2e-5, atol=3e-5)
        trials[split] = forecasts
        del p
    users, feeds = (val[k].to_numpy() for k in ("user_id","feed_id"))
    n = val["M"].to_numpy()
    y = labels["target"].to_numpy()
    for stage, scope in [("oof", masks["all"]), ("temporal", masks["late"])]:
        base = anchor("strict_cohort", stage, n)
        pool = trials["val"]
        forecasts = {**pool, "anchor":base, "context_residual": base + .25*(pool["context"]-pool["original"])}
        pack, previous = {}, {}
        for tag, s in forecasts.items():
            obs, signature = scores.official_report(labels, s, val, vg, {"held":scope})
            v = ndcg_per_feed(s, y, n.cumsum()-n, n)[scope]
            np.testing.assert_allclose(v.mean(), obs["held"], atol=1e-10, rtol=0)
            pack[tag] = obs["held"]
            previous[tag] = v
        for tag, ref in [("context","original"),("context","constant"),("context_residual","anchor")]:
            pack[f"{tag}_minus_{ref}"] = blend.pair(previous[tag], previous[ref], users[scope], feeds[scope])
        results["official"][stage] = pack
    results["scorer"] = signature
    pool = trials["test"]
    test_s = anchor("strict_cohort", "test", test["M"].to_numpy())+.25*(pool["context"]-pool["original"])
    results["submission"] = blend.serialize_submission(DEST/"submission.parquet", test_s, test_keys, blend.TEMPLATE)
    (DEST/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(results["official"], flush=True)


if __name__ == "__main__":
    main()
