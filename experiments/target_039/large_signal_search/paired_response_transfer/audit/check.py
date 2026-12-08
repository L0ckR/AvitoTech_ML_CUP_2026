"""Audit order reversals on actual choices, with a frozen local ballot and held-buyer cross-fitting."""

import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.special import expit
from scipy.optimize import minimize_scalar
from ..run import WORK, load, inputs, HERE as SOURCE
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import (
    components,
    centered,
    calibration,
    ranked_metrics,
    official_scorer,
    FIT_END,
    TUNE_END,
    OOF,
    R02,
    SEEDS,
)
from ...cross_category_audience.evaluate import combine
from ...exact_covisits.recent.release import arrays, apply, HERE as COV, depths
from ...full_list_sampling.evaluate import pairwise

HERE = Path(__file__).resolve().parent
CACHE = WORK / "audit"
RADIUS = 0.25
MODELS = ["ordinary", "weighted", "shuffled"]


def prepare():
    CACHE.mkdir(exist_ok=True)
    raw, fit, anchor, bases, _ = baselines()
    d, _, _ = load("val")
    key = ["feed_id", "item_id", "target"]
    assert d.select(key).cast(raw.select(key).schema).equals(raw.select(key))
    f, i, t, y, u = [
        raw[k].to_numpy()
        for k in ["feed_id", "item_id", "timestamp", "target", "user_id"]
    ]
    c = d["category_id"].to_numpy()
    st, n = components(f)
    tc = np.sort(t[st][fit[st]])[fit[st].sum() * 2 // 3]
    prior = fit & (t >= tc)
    adapt = fit & (t < tc) & ~np.isin(u, u[prior & (u > 0)])
    assert np.unique(f[adapt]).size == 5006 and np.unique(f[prior]).size == 2524
    assert not np.intersect1d(u[adapt & (u > 0)], u[prior & (u > 0)]).size
    keys, old, new = arrays("val")
    assert keys.cast(raw.select(key[:2]).schema).equals(raw.select(key[:2]))
    public = apply(
        bases["choice_release"],
        old,
        new,
        f,
        json.loads((COV / "submission.json").read_text())["calibration"],
    )
    # Refit both public blend layers without any recipient labels when scoring the earlier audit period.
    pred = pl.read_parquet(
        "/tmp/avito-choice-expert/validation-predictions-equal-42-666.parquet"
    ).sort("feed_id", "item_id")
    assert pred.select(key).cast(raw.select(key).schema).equals(raw.select(key))
    inc, _ = calibration(
        anchor,
        pred["direct"].to_numpy() - pred["intrinsic"].to_numpy(),
        y,
        f,
        adapt,
        st,
        n,
    )
    protected, coef = combine(inc.astype(float), [old, new], y, adapt, f)
    base = public.copy()
    base[prior] = protected[prior]
    # Mean native per-seed logits supply a common r02-distance diagnostic.
    before = t <= FIT_END
    r02 = np.zeros(len(t), "f4")
    for k, m, path in [
        (k, m, path)
        for k in SEEDS
        for m, path in [
            (before, OOF / f"oof_nn_seed-{k}.parquet"),
            (~before, R02 / f"seed-{k}/validation_predictions.parquet"),
        ]
    ]:
        e = pl.read_parquet(path).sort("feed_id", "item_id")
        assert (
            e.select(key).cast(raw.select(key).schema).equals(raw.filter(m).select(key))
        )
        r02[m] += e["score"].to_numpy().astype("f4") / len(SEEDS)
    zz = np.load(WORK / "scores.npz")
    sx = [zz[k].astype("f8") for k in MODELS]
    scales = [float(centered(x, st, n)[prior].std()) for x in sx]
    norm = [x / scale for x, scale in zip(sx, scales)]
    vote = np.zeros((len(f), 2), "f4")
    eligible = prior | (t > FIT_END)
    for a, g in zip(st[eligible[st]], n[eligible[st]]):
        loc = slice(a, a + g)
        cat = c[loc]
        z = base[loc].astype(float)
        # Every candidate pair receives the same support in the real and shuffled arms.
        l, r = np.triu_indices(g, 1)
        db = z[l] - z[r]
        m = (cat[l] == cat[r]) & (cat[l] > 0) & (np.abs(db) <= RADIUS)
        l, r, db = l[m], r[m], db[m]
        if not len(l):
            continue
        near = np.exp(-0.5 * (db / RADIUS) ** 2)
        delta = [v[loc][l] - v[loc][r] for v in norm]
        mag = np.bincount(l, near, minlength=g) + np.bincount(r, near, minlength=g) + 2
        for j, (arm, sham) in enumerate([(1, 2), (2, 1)]):
            o, x, h = delta[0], delta[arm], delta[sham]
            effective = (o * h > 0) & (x * o < 0)
            strength = near * effective * (expit(x) - 0.5 * (expit(o) + expit(h)))
            vote[loc, j] = (
                np.bincount(l, strength, minlength=g)
                - np.bincount(r, strength, minlength=g)
            ) / mag
    owners = u.astype("i8")
    anon = owners == 0
    owners[anon] = -1 - f[anon].astype("i8")
    persons = np.unique(owners[prior])
    rng = np.random.default_rng(443112)
    fold = rng.permutation(len(persons)) % 5
    identity = np.searchsorted(persons, owners)
    row_fold = fold[identity.clip(max=len(fold) - 1)]
    desc = dict(
        prior_feeds=int(np.unique(f[prior]).size),
        fit_feeds=int(np.unique(f[adapt]).size),
        threshold_timestamp=int(tc),
        prior_known_buyers=int(len(np.unique(u[prior & (u > 0)]))),
        anonymous_prior=int(np.unique(f[prior & (u == 0)]).size),
        rebuilt_covisit_coef=coef,
        scales=scales,
        nearest_base_logit=RADIUS,
        folds=[],
    )
    get = lambda name: len(np.unique(f[name]))
    for k in range(5):
        a = prior & (row_fold != k)
        b = prior & (row_fold == k)
        assert not np.intersect1d(owners[a], owners[b]).size
        desc["folds"].append(dict(train_feeds=get(a), scored_feeds=get(b)))
    np.savez(
        CACHE / "prep.npz",
        f=f,
        i=i,
        t=t,
        y=y,
        c=c,
        b=base,
        r02=r02,
        prior=prior,
        fold=row_fold,
        vote=vote,
        **{k: v for k, v in zip(MODELS, sx)},
    )
    (HERE / "provenance.json").write_text(json.dumps(desc, indent=2) + "\n")


def coeff(b, x, y, f, m):
    fb = f[m]
    st, n = components(fb)
    yy = y[m].astype(float)
    yy /= np.repeat(np.add.reduceat(yy, st).clip(1), n)
    base = b[m].astype(float)
    xs = x[m].astype(float)
    scale = max(xs.std(), 1e-5)
    xs /= scale

    def obj(beta):
        logit = base + beta * xs
        r = logit - np.repeat(np.maximum.reduceat(logit, st), n)
        lp = r - np.repeat(np.log(np.add.reduceat(np.exp(r), st)), n)
        return -(yy @ lp) / len(n) + 0.005 * beta**2

    res = minimize_scalar(obj, method="bounded", bounds=(0, 2), options={"xatol": 1e-8})
    return float(res.x / scale) if obj(res.x) < obj(0) else 0.0


def score():
    z = np.load(CACHE / "prep.npz")
    f, y, b, prior, fold, x = [z[k] for k in ["f", "y", "b", "prior", "fold", "vote"]]
    pred = np.empty_like(x, dtype="f4")
    params = {}
    for j, name in enumerate(["real", "sham"]):
        cf = []
        for k in range(5):
            w = coeff(b, x[:, j], y, f, prior & (fold != k))
            cf.append(w)
            select = prior & (fold == k)
            pred[select, j] = b[select] + w * x[select, j]
        w = coeff(b, x[:, j], y, f, prior)
        pred[~prior, j] = b[~prior] + w * x[~prior, j]
        params[name] = dict(outer_coefficient=w, crossfit=cf)
    np.save(CACHE / "corrected.npy", pred)
    (HERE / "frozen.json").write_text(json.dumps(params, indent=2) + "\n")


def transport():
    d, a, z = load("val")
    src = json.loads((SOURCE / "sources.json").read_text())
    xx = inputs(d, a, z, np.arange(len(d)))
    raw = xx @ np.asarray(src["src"])
    random = xx @ np.asarray(src["randomized"])
    np.testing.assert_allclose(
        random - raw, np.load(WORK / "scores.npz")["odds_shift"], atol=1e-10
    )
    np.save(CACHE / "transport.npy", np.column_stack([raw, random]))


def contrasts(Z, pred, m):
    f, i, y, b, c, r02 = [Z[k][m] for k in ["f", "i", "y", "b", "c", "r02"]]
    mat = np.column_stack([b, *[Z[k][m] for k in MODELS], pred[m, 0], pred[m, 1]])
    names = ["incumbent", *MODELS, "ballot", "sham_ballot"]
    spans, sz = components(f)
    rb = depths(b, f, i, y)
    ls = []
    rs = []
    fs = []
    for no, (a, n) in enumerate(zip(spans, sz)):
        ix = np.arange(a, a + n)
        positive = ix[(y[ix] > 0) & (i[ix] > 0)]
        negative = ix[(y[ix] == 0) & (i[ix] > 0)]
        if not len(positive) or not len(negative):
            continue
        l = np.repeat(positive, len(negative))
        r = np.tile(negative, len(positive))
        ok = i[l] != i[r]
        ls.append(l[ok])
        rs.append(r[ok])
        fs.append(np.full(ok.sum(), no, "i4"))
    left, right, feed = map(np.concatenate, [ls, rs, fs])
    delta = mat[left] - mat[right]
    sc = delta > 0
    teacher = np.load(CACHE / "transport.npy", mmap_mode="r")[m]
    old, new = (teacher[left] - teacher[right]).T
    reversed_order = (old * new) < 0
    large = abs(new - old) >= np.log(1.5)
    same = (c[left] > 0) & (c[left] == c[right])
    close = abs(delta[:, 0]) <= RADIUS
    deep = (rb[left] > 30) & (rb[right] <= 10)
    subset = {
        "all": np.ones(len(left), bool),
        "same_category": same,
        "different_category": ~same,
        "same_near_incumbent": same & close,
        "different_near_incumbent": ~same & close,
        "same_near_native_r02": same & (abs(r02[left] - r02[right]) <= RADIUS),
        "same_near_ordinary": same & (abs(delta[:, 1]) <= RADIUS),
        "deep_against_top10": deep,
        "deep_same_against_top10": deep & same,
        "incumbent_top10_either": (rb[left] <= 10) | (rb[right] <= 10),
        "source_disagrees_with_both": (sc[:, 1] == sc[:, 3]) & (sc[:, 2] != sc[:, 1]),
        "teacher_reversal": reversed_order,
        "same_teacher_reversal": same & reversed_order,
        "teacher_large_shift": large,
        "same_near_teacher_large_shift": same & close & large,
        "same_near_weighted_unique": same
        & close
        & (sc[:, 1] == sc[:, 3])
        & (sc[:, 2] != sc[:, 1]),
    }
    out = {}
    for k, mask in subset.items():
        s = sc[mask]
        fs = feed[mask]
        count = np.bincount(fs, minlength=len(sz))
        den = count.clip(1)
        if not len(s):
            continue
        rate = {
            n: float(
                (np.bincount(fs, weights=s[:, j], minlength=len(sz)) / den)[
                    count > 0
                ].mean()
            )
            for j, n in enumerate(names)
        }
        movements = {}
        for a, h in [(2, 1), (2, 3), (2, 0), (1, 0), (4, 0), (5, 0)]:
            up = s[:, a] & ~s[:, h]
            down = ~s[:, a] & s[:, h]
            movements[names[a] + "_vs_" + names[h]] = dict(
                fixed=int(up.sum()),
                lost=int(down.sum()),
                per_feed_delta=rate[names[a]] - rate[names[h]],
                of_fixed_already_correct_by_incumbent=int((up & s[:, 0]).sum()),
                of_losses_already_wrong_by_incumbent=int((down & ~s[:, 0]).sum()),
            )
        out[k] = dict(
            pairs=int(mask.sum()),
            feeds=int((count > 0).sum()),
            accuracy_equal_feed=rate,
            movement=movements,
        )
    candidate = {}
    judge = official_scorer()
    for j, n in enumerate(names):
        official = judge(
            pl.DataFrame({"feed_id": f, "target": y, "score": mat[:, j].astype("f4")})
        )["ndcg"]
        raw = ranked_metrics(mat[:, j], f, i, y)[0]
        np.testing.assert_allclose(raw.mean(), official, atol=1e-12)
        candidate[n] = dict(ndcg=official, vs_incumbent=pairwise(mat[:, j], b, f, i, y))
        if n in ["weighted", "shuffled"]:
            candidate[n]["vs_ordinary"] = pairwise(mat[:, j], mat[:, 1], f, i, y)
    return dict(feeds=len(sz), rows=len(f), native=candidate, pairs=out)


def report(external):
    Z = np.load(CACHE / "prep.npz")
    p = np.load(CACHE / "corrected.npy")
    t, prior = Z["t"], Z["prior"]
    f = Z["f"]
    cutoff = int(np.median(t[prior][components(f[prior])[0]]))
    masks = (
        [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]
        if external
        else [
            ("prior", prior),
            ("first", prior & (t <= cutoff)),
            ("second", prior & (t > cutoff)),
        ]
    )
    out = {}
    for k, m in masks:
        out[k] = contrasts(Z, p, m)
        print(
            k,
            [(k, round(v["ndcg"], 6)) for k, v in out[k]["native"].items()],
            flush=True,
        )
    (HERE / ("outer.json" if external else "prior.json")).write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("step", choices=["prepare", "fit", "transport", "prior", "outer"])
    args = arg.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "fit":
        score()
    elif args.step == "transport":
        transport()
    else:
        report(args.step == "outer")
