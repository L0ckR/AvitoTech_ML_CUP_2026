"""Freeze group-prior learning, conditional effects and full-list deployment on independent waves."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from .....sequential_transducer.context_readout.fit import make_baseline
from .....target_guided_updates.evaluate import assess, compare, official_scorer
from ..evaluate import GRID
from .stage import ARCHIVE, HERE, OBS, SRC, WORK, K, save


def estimate(z, d):
    off = d["off"]
    y = d["y"]
    nf = len(off) - 1
    size = np.diff(off)
    repf = np.repeat(np.arange(nf), size)
    group = z["membership"] + K * repf
    labels = np.bincount(group, weights=y, minlength=K * nf).reshape(nf, K)
    target = labels / labels.sum(1, keepdims=True)
    valid = np.arange(K)[None, :] < z["gsize"][:, None]
    m = z["mass"].astype("f8")
    logp = np.log(np.maximum(m, 1e-20))
    masks = d["fit"]
    priors = {"base": m}
    params = {}
    models = {}
    for name, k, stop in [
        ("learned", "dx", 34),
        ("foreign", "shamx", 34),
        ("static", "dx", 22),
    ]:
        X = z[k][:, :, :stop].astype("f8")
        w = (valid[masks] / z["gsize"][masks, None]) / masks.sum()
        mu = (X[masks] * w[:, :, None]).sum((0, 1))
        s = np.sqrt(((X[masks] - mu) ** 2 * w[:, :, None]).sum((0, 1))).clip(0.02)
        x = np.clip((X - mu) / s, -6, 6)
        xf = x[masks]
        tm = target[masks]
        off0 = logp[masks]
        vf = valid[masks]
        nfit = int(masks.sum())

        def loss(v, xx=xf, vf=vf, off0=off0, tm=tm, nfit=nfit):
            scores = np.where(vf, off0 + xx @ v, -1e5)
            mx = scores.max(1, keepdims=True)
            ee = np.exp(scores - mx)
            den = ee.sum(1, keepdims=True)
            pp = ee / den
            objective = ((mx[:, 0] + np.log(den[:, 0])) - (tm * scores).sum(1)).mean()
            return float(objective + 0.5 * 0.08 * (v @ v)), xx.reshape(
                -1, xx.shape[-1]
            ).T @ ((pp - tm) / nfit).ravel() + 0.08 * v

        result = minimize(
            loss,
            np.zeros(stop),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 250},
        )
        assert result.success, np.max(abs(result.jac))
        priors[name] = softmax(np.where(valid, logp + x @ result.x, -1e5), axis=1)
        params.update(
            {name + "_mu": mu, name + "_sd": s, name + "_coefficient": result.x}
        )
        models[name] = {
            "steps": result.nit,
            "objective": float(result.fun),
            "gradient_inf": float(abs(result.jac).max()),
        }
    diagnostics = {}
    for key in ("fit", "cal", "early", "late"):
        mask = d[key]
        elig = mask & (z["obs_group"] >= 0)
        rr = np.flatnonzero(elig)
        res = {}
        for name, p in priors.items():
            chosen = p.argmax(1)
            mass = (p * target).sum(1)
            res[name] = {
                "logloss": float(
                    -(np.log(p[mask].clip(1e-20)) * target[mask]).sum(1).mean()
                ),
                "mean_mass_per_positive_group": float(mass[mask].mean()),
                "mass_on_any_positive_group": float(
                    (p[mask] * (labels[mask] > 0)).sum(1).mean()
                ),
                "map_has_any_positive": float(
                    (labels[np.flatnonzero(mask), chosen[mask]] > 0).mean()
                ),
                "map_fraction_of_positives": float(
                    target[np.flatnonzero(mask), chosen[mask]].mean()
                ),
                "fixed_multi_exact_A_group_accuracy": float(
                    np.mean(chosen[rr] == z["obs_group"][rr])
                ),
                "fixed_multi_mass_on_A_group": float(p[rr, z["obs_group"][rr]].mean()),
            }
        diagnostics[key] = res
    np.savez(HERE / "group-model.npz", **params)
    return priors, {"training": models, "metrics": diagnostics}


def center(v, st, sz):
    return v - np.repeat(np.add.reduceat(v, st) / sz, sz)


def evaluate_reveal(z, d, b):
    upstream = json.loads((HERE.parent / "ranking.json").read_text())["observed"]
    factor = upstream["scale"]["common"]
    dose = upstream["chosen"]
    old = np.load(SRC / "val.npz")
    corr = {k: z["reveal"][:, j] for j, k in enumerate(OBS)}
    valid = old["valid"]
    repl = z["obs_size"] > 1
    off = d["off"]
    size = np.diff(off)
    include = np.repeat(valid, size)
    include[old["seed"][valid]] = False
    ret = {"original_dose": dose, "original_scale": factor, "scopes": {}}

    def score(subset, tag, weight, verify=False):
        row = include & np.repeat(subset, size)
        return assess(
            (b[row].astype("f8") + weight * corr[tag][row]).astype("f4"),
            d["f"][row],
            d["i"][row],
            d["y"][row],
            official_scorer() if verify else None,
        )

    cal = d["cal"] & valid

    def scale_on_fit():
        row = include & np.repeat(d["fit"], size)
        f = d["f"][row]
        st = np.r_[0, 1 + np.flatnonzero(np.diff(f))]
        n = np.diff(np.r_[st, len(f)])
        w = 1 / np.repeat(n * len(n), n)
        return float(
            np.sqrt(
                (w @ center(b[row].astype("f8"), st, n) ** 2)
                / (w @ center(corr["center"][row].astype("f8"), st, n) ** 2)
            )
        )

    fac2 = scale_on_fit()
    base = score(cal, "exact", 0.0)
    curve = [
        float((score(cal, "center", a * fac2)["ndcg"] - base["ndcg"]).mean())
        for a in GRID
    ]
    dose2 = GRID[int(np.argmax(curve))]
    ret.update(center_scale=fac2, center_alpha=dose2, center_calibration=curve)
    for wave in ("early", "late"):
        for key, sub in [
            ("all", d[wave] & valid),
            ("with_alternative", d[wave] & valid & repl),
            ("singleton", d[wave] & valid & ~repl),
        ]:
            count = int(sub.sum())
            if not count:
                ret["scopes"][wave + "_" + key] = {"feeds": 0}
                continue
            row = include & np.repeat(sub, size)
            ref = score(sub, "exact", 0, True)
            out = {}
            for caltag, weight in [
                ("inherited", dose * factor),
                ("retuned_center", dose2 * fac2),
            ]:
                out[caltag] = {}
                for arm in OBS:
                    m = score(
                        sub,
                        arm,
                        weight,
                        arm in ("exact", "center") and caltag == "inherited",
                    )
                    out[caltag][arm] = compare(m, ref, d["y"][row])
            ret["scopes"][wave + "_" + key] = {
                "feeds": count,
                "base_ndcg": float(ref["ndcg"].mean()),
                "mean_members": float(z["obs_size"][sub].mean()),
                "arms": out,
            }
            if key == "all":
                exact = out["inherited"]["exact"]["delta"]
                actual = upstream["waves"][wave]["selected"]["real"]["delta"]
                assert abs(exact - actual) < 2e-8, (exact, actual)
    return ret


def deploy(z, d, b, priors):
    off = d["off"]
    size = np.diff(off)
    st = off[:-1]
    matrices = {
        arm: np.load(WORK / (arm + "-conditional.npy"), mmap_mode="r")
        for arm in ("real", "sham")
    }
    raw = {
        k: np.zeros(len(b), "f4")
        for k in (
            "learned_real",
            "base_real",
            "foreign_real",
            "static_real",
            "learned_sham",
        )
    }
    for j, (a, n) in enumerate(zip(st, size)):
        sl = slice(a, a + n)
        k = z["gsize"][j]
        bb = b[sl].astype("f8")
        p = softmax(bb)
        for arm, mat in matrices.items():
            q = softmax(bb[:, None] + mat[sl, :k].astype("f8"), axis=0)
            for key, prior in priors.items():
                name = key + "_" + arm
                if name not in raw:
                    continue
                v = q @ prior[j, :k]
                raw[name][sl] = np.log(v / p)

    def score(w, s, val, verify=False):
        rr = np.repeat(d[w], size)
        v = (b[rr].astype("f8") + s[rr] * val).astype("f4")
        return assess(
            v, d["f"][rr], d["i"][rr], d["y"][rr], official_scorer() if verify else None
        )

    rows = np.repeat(d["fit"], size)
    weight = 1 / (np.repeat(size, size)[rows] * d["fit"].sum())
    bf = center(b.astype("f8"), st, size)
    scale = float(
        np.sqrt(
            (weight @ bf[rows] ** 2)
            / (weight @ center(raw["learned_real"].astype("f8"), st, size)[rows] ** 2)
        )
    )
    rb = {w: score(w, raw["learned_real"], 0.0, True) for w in ["cal", "early", "late"]}
    curve = {
        k: [
            float((score("cal", s, a * scale)["ndcg"] - rb["cal"]["ndcg"]).mean())
            for a in GRID
        ]
        for k, s in raw.items()
    }
    selected = GRID[int(np.argmax(curve["learned_real"]))]
    ret = {"dose": selected, "common_scale": scale, "calibration": curve, "waves": {}}
    for tag in ("early", "late"):
        rr = np.repeat(d[tag], size)
        base = rb[tag]
        res = {}
        for nm, a in [("selected", selected), ("one_eighth", 0.125)]:
            pred = {
                k: score(tag, s, a * scale, k == "learned_real" and nm == "selected")
                for k, s in raw.items()
            }
            res[nm] = {k: compare(v, base, d["y"][rr]) for k, v in pred.items()}
            res[nm]["direct_comparisons"] = {
                k: compare(pred["learned_real"], pred[k], d["y"][rr])
                for k in ("base_real", "foreign_real", "learned_sham")
            }
        ret["waves"][tag] = res
    # Test whether the supervised prior works directly even when a conditional model is unnecessary.
    feed = np.repeat(np.arange(len(size)), size)
    lab = z["membership"]
    lograw = {
        k: np.log(priors[k][feed, lab] / priors["base"][feed, lab])
        for k in ("learned", "static", "foreign")
    }
    direct_scale = float(
        np.sqrt(
            (weight @ bf[rows] ** 2)
            / (weight @ center(lograw["learned"], st, size)[rows] ** 2)
        )
    )
    direct_curve = [
        float(
            (
                score("cal", lograw["learned"], a * direct_scale)["ndcg"]
                - rb["cal"]["ndcg"]
            ).mean()
        )
        for a in GRID
    ]
    direct_alpha = GRID[int(np.argmax(direct_curve))]
    direct = {
        "scale": direct_scale,
        "dose": direct_alpha,
        "curve": direct_curve,
        "waves": {},
    }
    for tag in ("early", "late"):
        rr = np.repeat(d[tag], size)
        direct["waves"][tag] = {}
        for name, v in lograw.items():
            direct["waves"][tag][name] = compare(
                score(tag, v, direct_alpha * direct_scale), rb[tag], d["y"][rr]
            )
    ret["direct_redistribution"] = direct
    return ret


def main():
    z = dict(np.load(WORK / "val.npz"))
    d = dict(np.load(ARCHIVE))
    base, b, old, _ = make_baseline()
    for k in ("f", "i", "y"):
        np.testing.assert_array_equal(d[k], base[k])
    np.testing.assert_array_equal(d["b"], b)
    np.testing.assert_array_equal(d["fit"], old[d["off"][:-1]])
    p, metrics = estimate(z, d)
    reveal = evaluate_reveal(z, d, b)
    full = deploy(z, d, b, p)
    save("results", {"group": metrics, "revealed": reveal, "full": full})
    print(
        "full",
        full["dose"],
        [
            full["waves"][w]["selected"]["learned_real"]["delta"]
            for w in ["early", "late"]
        ],
        flush=True,
    )
    for w in ["early", "late"]:
        a = reveal["scopes"][w + "_all"]["arms"]["inherited"]
        print(w, [(k, v["delta"]) for k, v in a.items()], flush=True)


if __name__ == "__main__":
    main()
