"""One feed-specific logit shift of the union of two exact-witness banks, calibrated on earlier choices."""

import argparse, json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logit, expit
from scipy.spatial import cKDTree
from ...release import arrays, apply, HERE as BANK
from .....organic_choices.evaluate import baselines
from .....cross_category_audience.evaluate import combine
from .....choice_expert.evaluate import (
    components,
    calibration,
    ranked_metrics,
    official_scorer,
    FIT_END,
    TUNE_END,
)
from .....witness_choice.stage import WORK as WITNESS
from .....full_list_sampling.evaluate import pairwise
from .....assignment_competition.stage import WORK as ASSIGN

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-exact-covisit-context-gate")
ALPHAS = [0.0, 0.25, 0.5, 1.0]
PENALTY = 0.02


def prepare():
    WORK.mkdir(exist_ok=True)
    raw, allowed, anchor, archive, _ = baselines()
    keys, old, new = arrays("val")
    f, i, y, t, u = [
        raw[k].to_numpy()
        for k in ["feed_id", "item_id", "target", "timestamp", "user_id"]
    ]
    assert keys.cast(raw.select("feed_id", "item_id").schema).equals(
        raw.select("feed_id", "item_id")
    )
    a, n = components(f)
    q = np.repeat(np.arange(len(n)), n)
    cut = np.sort(t[a][allowed[a]])[allowed[a].sum() * 2 // 3]
    hold = allowed & (t >= cut)
    train = allowed & (t < cut) & ~np.isin(u, u[hold & (u > 0)])
    assert np.unique(f[hold]).size == 2524 and np.unique(f[train]).size == 5006
    public = apply(
        archive["choice_release"],
        old,
        new,
        f,
        json.loads((BANK / "submission.json").read_text())["calibration"],
    )
    pred = pl.read_parquet(
        "/tmp/avito-choice-expert/validation-predictions-equal-42-666.parquet"
    ).sort("feed_id", "item_id")
    assert (
        pred.select("feed_id", "item_id", "target")
        .cast(raw.select("feed_id", "item_id", "target").schema)
        .equals(raw.select("feed_id", "item_id", "target"))
    )
    personal = pred["direct"].to_numpy() - pred["intrinsic"].to_numpy()

    def rebuild(mask):
        v, _ = calibration(anchor, personal, y, f, mask, a, n)
        return combine(v.astype(float), [old, new], y, mask, f)[0]

    b = public.copy()
    b[hold] = rebuild(train)[hold]
    ids = u.astype("i8")
    anon = ids == 0
    ids[anon] = -1 - f[anon].astype("i8")
    owners = np.unique(ids[train])
    folds = np.random.default_rng(31977).permutation(len(owners)) % 4
    fold = folds[np.searchsorted(owners, ids).clip(max=len(owners) - 1)]
    for k in range(4):
        fit = train & (fold != k)
        ev = train & (fold == k)
        assert not np.intersect1d(ids[fit], ids[ev]).size
        b[ev] = rebuild(fit)[ev]
    data = pl.read_parquet(
        WITNESS / "val/rows.parquet", columns=["feed_id", "item_id", "category_id"]
    )
    assert data.select("feed_id", "item_id").cast(keys.schema).equals(keys)
    ct = np.fromfile(WITNESS / "val/counts.bin", dtype="i4").reshape(-1, 3)
    np.testing.assert_array_equal(ct[:, 1], n)
    h = np.fromfile(WITNESS / "val/hist.bin", dtype="i4").reshape(-1, 7)
    hq = np.repeat(np.arange(len(n)), ct[:, 2])
    recent = h[:, 5] < 32
    hist = np.bincount(
        64 * hq[recent] + h[recent, 2].clip(0), minlength=len(n) * 64
    ).reshape(-1, 64)
    mode = hist.argmax(1)
    candidate_category = data["category_id"].to_numpy()
    zz = np.memmap(WITNESS / "val/recent.bin", mode="r", dtype="f4").reshape(-1, 29)
    np.testing.assert_array_equal(zz[:, 1] > 0, new)
    aa = np.load(ASSIGN / "val.npy", mmap_mode="r")
    w = old | new

    def total(v):
        return np.add.reduceat(v.astype("f8"), a)

    def frac(v, m):
        return total(v * m) / total(m).clip(1e-10)

    e = np.exp(b.astype(float) - np.repeat(np.maximum.reduceat(b, a), n))
    p = e / np.repeat(total(e), n)
    mass = total(p * w)

    def weigh(v, g):
        return frac(v, p * g)

    seen = total(w)
    # Group properties and reliability of recent witnesses, all available prior to response.
    common = dict(
        log_length=np.log1p(n), base_witness_mass=mass, covered_fraction=seen / n
    )
    feat = dict(
        log_history_size=np.log1p(ct[:, 2]),
        both_share=frac(old & new, w),
        fresh_only_share=frac(new & ~old, w),
        both_group_model_weight=weigh(old & new, w),
        fresh_only_group_model_weight=weigh(new & ~old, w),
        mean_independent_donors=weigh(np.log1p(zz[:, 3]), new),
        support_by_multiple_donors=weigh(zz[:, 10] > 0, new),
        specificity=weigh(zz[:, 9] / np.maximum(1, zz[:, 2]), new),
        nonview_history_share=weigh(zz[:, 19] / np.maximum(0.001, zz[:, 8]), new),
        recent_history_strength=weigh(zz[:, 14] / np.maximum(0.001, zz[:, 8]), new),
        same_category_anchor_share=weigh(zz[:, 16] / np.maximum(0.001, zz[:, 8]), new),
        maximum_witness_cosine=weigh(zz[:, 23], new),
        independent_geometry_contrast=weigh(aa[:, 0], w) - weigh(aa[:, 0], ~w),
        history_category_agreement=weigh(candidate_category == mode[q], w)
        - weigh(candidate_category == mode[q], ~w),
        history_specificity=np.divide(hist.max(1), hist.sum(1).clip(1)),
    )
    label = total(y * w) / total(y).clip(1)
    assert (
        np.all(total(y) >= 1)
        and np.isfinite(np.column_stack(list(feat.values()))).all()
    )
    phase = np.full(len(n), -1, "i4")
    phase[train[a]] = 0
    phase[hold[a]] = 1
    phase[(t[a] > FIT_END) & (t[a] <= TUNE_END)] = 2
    phase[t[a] > TUNE_END] = 3
    X = np.column_stack([*common.values(), *feat.values()])
    xs = X.copy()
    mixed = np.logical_and(seen > 0, seen < n)
    rng = np.random.default_rng(41397)
    owner = ids[a]
    donor_distance = {}
    for k in range(4):
        ix = np.flatnonzero((phase == k) & mixed)
        coord = np.column_stack([np.log(n[ix]), seen[ix] / n[ix], mass[ix]])
        coord /= coord.std(0).clip(0.01)
        tree = cKDTree(coord)
        distance, neighbors = tree.query(coord, k=12)
        selected = []
        for j, options in enumerate(neighbors):
            options = options[owner[ix[options]] != owner[ix[j]]]
            assert len(options)
            selected.append(rng.choice(options[:6]))
        selected = np.asarray(selected)
        xs[ix, len(common) :] = X[ix[selected], len(common) :]
        donor_distance[str(k)] = dict(
            mean_length_delta=float(abs(n[ix] - n[ix[selected]]).mean()),
            mean_witness_fraction_delta=float(
                abs(X[ix, 2] - X[ix[selected], 2]).mean()
            ),
            mean_mass_delta=float(abs(mass[ix] - mass[ix[selected]]).mean()),
        )
    np.savez(
        WORK / "data.npz",
        X=X,
        sham=xs,
        mass=mass,
        mixed=mixed,
        label=label,
        phase=phase,
        score=b,
        w=w,
        f=f,
        i=i,
        y=y,
        n=n,
    )
    (HERE / "inputs.json").write_text(
        json.dumps(
            dict(
                features=[*common, *feat],
                fit_feeds=5006,
                scale_feeds=2524,
                split_time=int(cut),
                sham=donor_distance,
            ),
            indent=2,
        )
        + "\n"
    )


def offset(z):
    return logit(z.clip(1e-9, 1 - 1e-9))


def fitmodel(X, mask, mass, target):
    xx = X[mask]
    mean = xx.mean(0)
    scale = xx.std(0).clip(0.01)
    design = np.column_stack([np.ones(len(X)), ((X - mean) / scale).clip(-5, 5)])
    fit = design[mask]
    off = offset(mass[mask])
    y = target[mask]

    def obj(w):
        p = off + fit @ w
        return np.mean(np.logaddexp(0, p) - y * p) + PENALTY / 2 * sum(
            w[1:] ** 2
        ), fit.T @ (expit(p) - y) / len(y) + PENALTY * np.r_[0.0, w[1:]]

    result = minimize(
        obj,
        np.zeros(fit.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-8},
    )
    assert result.success
    return design @ result.x, dict(
        coef=result.x.tolist(), mean=mean.tolist(), scale=scale.tolist()
    )


def loss(target, prob):
    p = prob.clip(1e-10, 1 - 1e-10)
    return float(-np.mean(target * np.log(p) + (1 - target) * np.log1p(-p)))


def finish(outer):
    d = np.load(WORK / "data.npz")
    X, sham, mass, mix, yfeed, phase, b, w, f, i, y, n = [
        d[k]
        for k in [
            "X",
            "sham",
            "mass",
            "mixed",
            "label",
            "phase",
            "score",
            "w",
            "f",
            "i",
            "y",
            "n",
        ]
    ]
    fit = mix & (phase == 0)
    prior = phase == 1
    a = np.r_[0, np.cumsum(n)[:-1]]
    assert len(np.unique(f)) == len(n)
    frozen = {} if not outer else json.loads((HERE / "frozen.json").read_text())
    scores = {"base": b}
    deltas = {}
    for k, xx in [("constant", X[:, :0]), ("matched_sham", sham), ("context", X)]:
        shift, params = fitmodel(xx, fit, mass, yfeed)
        shift[~mix] = 0

        def apply(alpha):
            return (b.astype(float) + np.repeat(alpha * shift, n) * w).astype("f4")

        if not outer:
            m = np.repeat(prior, n)
            grid = {
                str(alpha): float(
                    ranked_metrics(apply(alpha)[m], f[m], i[m], y[m])[0].mean()
                )
                for alpha in ALPHAS
            }
            best = max(ALPHAS, key=lambda alpha: grid[str(alpha)])
            frozen[k] = dict(
                params=params,
                ndcg_on_scale_period=grid,
                alpha=best,
                mean_before_scale=float(shift[prior & mix].mean()),
                sd_before_scale=float(shift[prior & mix].std()),
            )
        else:
            np.testing.assert_allclose(
                params["coef"], frozen[k]["params"]["coef"], rtol=0, atol=1e-10
            )
        scores[k] = apply(frozen[k]["alpha"])
        deltas[k] = shift
    if not outer:
        (HERE / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
        print({k: v["alpha"] for k, v in frozen.items()}, flush=True)
        return
    results = {}
    for wave, k in [("early", 2), ("late", 3)]:
        m = np.repeat(phase == k, n)
        sel = (phase == k) & mix
        report = dict(
            feeds=int((phase == k).sum()),
            mixed_feeds=int(sel.sum()),
            full={},
            fraction_target_loss={},
            fraction_loss_unshrunk={},
        )
        for tag, v in scores.items():
            s = v[m]
            z = official_scorer()(
                pl.DataFrame(dict(feed_id=f[m], target=y[m], score=s))
            )["ndcg"]
            check = ranked_metrics(s, f[m], i[m], y[m])[0]
            np.testing.assert_allclose(z, check.mean(), rtol=0, atol=1e-12)
            row = dict(ndcg=z, versus={})
            for ref in ["base", "constant", "matched_sham"]:
                row["versus"][ref] = pairwise(s, scores[ref][m], f[m], i[m], y[m])
            report["full"][tag] = row
            sh = np.zeros(len(n)) if tag == "base" else deltas[tag]
            scale = 0 if tag == "base" else frozen[tag]["alpha"]
            report["fraction_target_loss"][tag] = loss(
                yfeed[sel], expit(offset(mass[sel]) + scale * sh[sel])
            )
            report["fraction_loss_unshrunk"][tag] = loss(
                yfeed[sel], expit(offset(mass[sel]) + sh[sel])
            )
        results[wave] = report
        print(
            wave,
            [(a, round(z["ndcg"], 8)) for a, z in report["full"].items()],
            flush=True,
        )
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "fit", "outer"])
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    else:
        finish(a.action == "outer")
