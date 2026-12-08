"""Propagate each deployable anchor posterior through the same all-candidate native conditional, then score full NDCG."""

import numpy as np

from .....sequential_transducer.context_readout.fit import make_baseline
from .....target_guided_updates.evaluate import assess, compare, official_scorer
from ..evaluate import GRID
from .stage import ARCHIVE, SRC, WORK, save


def integration(d, g, priors):
    f = d["f"]
    p = g["prob"]
    names = list(priors)
    weights = np.stack([priors[k] for k in names])
    x = {"real_" + k: np.zeros(len(f), "f4") for k in names}
    x["sham_surrogate"] = np.zeros(len(f), "f4")
    h = np.load(WORK / "likelihood.npy", mmap_mode="r")
    old = np.load(SRC / "all-val.npz")["unknown_real"]
    error = 0
    for j, (a, b) in enumerate(zip(d["off"][:-1], d["off"][1:])):
        n = b - a
        sl = slice(a, b)
        if n < 2:
            continue
        mat = h[g["sq"][j] : g["sq"][j + 1]].reshape(n, n, 2).astype("f8")
        w = weights[:, sl]
        v = p[sl]
        term = w / (1 - v)
        den = term.sum(1, keepdims=True) - term
        for t in (0, 1):
            mix = w @ np.ascontiguousarray(mat[:, :, t])
            out = np.log(mix / den)
            assert np.isfinite(out).all()
            if t == 0:
                for name, cor in zip(names, out):
                    x["real_" + name][sl] = cor
                error = max(
                    error,
                    float(abs(x["real_unit"][sl] - old[sl]).max()),
                )
            else:
                x["sham_surrogate"][sl] = out[names.index("surrogate")]
    assert error < 5e-5
    return x, error


def results(family, raw, d, base):
    f, i, y = (d[k] for k in "fiy")
    off = d["off"]
    size = np.diff(off)
    st = off[:-1]
    fit = np.repeat(d["fit"], size)

    def c(v):
        return v - np.repeat(np.add.reduceat(v, st) / size, size)

    w = 1 / (np.repeat(size, size)[fit] * d["fit"].sum())
    ref_rms = np.sqrt(w @ c(base.astype("f8"))[fit] ** 2)
    true_rms = np.sqrt(w @ c(raw["surrogate"].astype("f8"))[fit] ** 2)
    fac = ref_rms / true_rms
    masks = {k: np.repeat(d[k], size) for k in ("cal", "early", "late")}
    baseassess = {
        k: assess(base[m], f[m], i[m], y[m], official_scorer())
        for k, m in masks.items()
    }

    def measure(tag, z, alpha, verify=False):
        mask = masks[tag]
        v = (
            base[mask]
            if not alpha
            else (base[mask].astype("f8") + alpha * fac * z[mask]).astype("f4")
        )
        return assess(
            v, f[mask], i[mask], y[mask], official_scorer() if verify else None
        )

    curve = {
        k: [
            float((measure("cal", s, a)["ndcg"] - baseassess["cal"]["ndcg"]).mean())
            for a in GRID
        ]
        for k, s in raw.items()
    }
    alpha = {k: GRID[int(np.argmax(v))] for k, v in curve.items()}
    out = {
        "scale": float(fac),
        "rms_true": true_rms,
        "fit_base_rms": ref_rms,
        "calibration": curve,
        "weights": alpha,
        "waves": {},
    }
    for wave in ["early", "late"]:
        ref = baseassess[wave]
        truth = y[masks[wave]]
        summary = {}
        for tag in ["own", "matched", "fixed_eighth"]:
            pred = {
                k: measure(
                    wave,
                    z,
                    alpha[k]
                    if tag == "own"
                    else alpha["surrogate"]
                    if tag == "matched"
                    else 0.125,
                    k == "surrogate" and tag == "own",
                )
                for k, z in raw.items()
            }
            summary[tag] = {
                "arms": {k: compare(v, ref, truth) for k, v in pred.items()},
                "real_vs": {
                    k: compare(pred["surrogate"], v, truth)
                    for k, v in pred.items()
                    if k != "surrogate"
                },
            }
        out["waves"][wave] = summary
    passed = all(
        out["waves"][wave]["own"]["arms"]["surrogate"]["delta"]
        > max(
            0.0,
            *[
                v["delta"]
                for k, v in out["waves"][wave]["own"]["arms"].items()
                if k != "surrogate"
            ],
        )
        for wave in ["early", "late"]
    )
    out["passes"] = passed
    print(
        family,
        fac,
        alpha["surrogate"],
        [
            out["waves"][w]["own"]["arms"]["surrogate"]["delta"]
            for w in ["early", "late"]
        ],
        passed,
        flush=True,
    )
    return out


def main():
    d = dict(np.load(ARCHIVE))
    g = dict(np.load(WORK / "graph.npz"))
    priors = dict(np.load(WORK / "priors.npz"))
    source, base, mask, _ = make_baseline()
    np.testing.assert_array_equal(base, d["b"])
    np.testing.assert_array_equal(mask[d["off"][:-1]], d["fit"])
    for k in ["f", "i", "y"]:
        np.testing.assert_array_equal(source[k], d[k])
    nextv, err = integration(d, g, priors)
    raw = {k[5:]: v for k, v in nextv.items() if k.startswith("real_")}
    raw["surrogate_with_sham_conditional"] = nextv["sham_surrogate"]
    direct = {k: np.log(v / g["prob"]).astype("f4") for k, v in priors.items()}
    increments = {k: v - raw["unit"] for k, v in raw.items()}
    # Matched residual of the sham conditional relative to its own standard Public prior.
    increments["surrogate_with_sham_conditional"] = (
        raw["surrogate_with_sham_conditional"]
        - np.load(SRC / "all-val.npz")["unknown_sham"]
    )
    out = {"unit_conditional_max_error": err, "grid": GRID}
    for label, z in [
        ("conditional", raw),
        ("direct", direct),
        ("conditional_change_from_unit", increments),
    ]:
        out[label] = results(label, z, d, base)
    out["eligible_for_test"] = (
        out["conditional"]["passes"]
        or out["direct"]["passes"]
        or out["conditional_change_from_unit"]["passes"]
    )
    save("ranking", out)


if __name__ == "__main__":
    main()
