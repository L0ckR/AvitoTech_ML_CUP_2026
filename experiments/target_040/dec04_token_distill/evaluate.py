"""Evaluate hidden-token external surrogates on original validation and in the historical ensemble."""

import json

import numpy as np
import polars as pl
from experiments.target_040 import validation
from experiments.target_040.fdx_pilot import blend
from experiments.target_040.dec04_ensemble.mixer import layout, transformed
from experiments.target_040.dec04_readout.ridge import (
    CACHE,
    FLAT,
    bootstrap,
    digest,
    score,
)
from .distill import OUT, PROXY, TOK


def predictions(split):
    d = {"old_proxy": np.load(PROXY / f"proxy-{split}.npy")}
    for name in ("independent", "proxy-corrected"):
        d[name] = np.load(OUT / f"{name}-{split}.npy")
    # Apply the smaller correction only when both donor estimates move the candidate in the same direction.
    h = np.load(OUT / f"heads-{split}.npy")
    e155 = 0.5 * (h[:, 0] + h[:, 2])
    e125 = 0.5 * (h[:, 1] + h[:, 3])
    d["E155-only"] = e155
    d["E125b-only"] = e125
    d["agreement"] = np.median(np.column_stack([d["old_proxy"], e155, e125]), axis=1)
    return d


def release_nonzero(recipe):
    f, _, _, g = layout("test")
    keys = np.column_stack(
        [f["feed_id"].to_numpy()[g], np.load(FLAT / "test/cand_item_id.npy")]
    )
    name = recipe["name"]
    logits = np.load(OUT / f"blend-{name}-test.npy")
    return blend.serialize_submission(
        OUT / "submission-hidden-proxy-experiment.parquet", logits, keys, blend.TEMPLATE
    )


def main():
    v, off, n, g = layout("val")
    yo = np.load(FLAT / "val/cand_target.npy")
    fi = v["feed_id"].to_numpy()
    buyers = v["user_id"].to_numpy()
    t = v["timestamp"].to_numpy()
    early = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    everyone = np.ones(len(n), bool)
    d = predictions("val")
    ref = TOK / "newton"
    controls = {
        where: np.load(ref / f"reference-{where}-val.npy")
        for where in ("temporal", "oof")
    }
    official, sig = validation.organizer_scorer(CACHE / "baseline.zip")

    def assess(forecast, baseline, masks):
        candidate = score(n, yo, forecast)
        reference = score(n, yo, baseline)
        q = {}
        for name, mask in masks.items():
            rr = mask[g]
            df = pl.DataFrame(
                {"feed_id": fi[g[rr]], "target": yo[rr], "score": forecast[rr]}
            )
            value = official(df)["ndcg"]
            np.testing.assert_allclose(
                value, candidate[mask].mean(), rtol=0.0, atol=1.0e-10
            )
            delta = (candidate - reference)[mask]
            q[name] = dict(
                ndcg=value,
                delta=float(delta.mean()),
                ci95=bootstrap(delta, buyers[mask], fi[mask], 20261204),
            )
        return q

    report = {
        "surrogate": {},
        "blends": {},
        "official_scorer_sha256": sig,
        "select_feeds": int(early.sum()),
        "late_feeds": int(late.sum()),
        "val_feeds": len(n),
        "test_feeds": 28595,
        "test_rows": 2904806,
        "val_rows": len(g),
    }
    for nm, value in d.items():
        report["surrogate"][nm] = assess(
            value, d["old_proxy"], {"early": early, "late": late, "all": everyone}
        )
    scales = {nm: transformed(x, off, n, g) for nm, x in d.items()}
    select = early[g]
    base = controls["temporal"][select]
    ey = yo[select]
    ens = n[early]
    trial = [
        dict(
            name="identity",
            form="replace",
            scale=1,
            weight=0.0,
            early=float(score(ens, ey, base).mean()),
        )
    ]

    def apply(base, mat, r):
        name = r["name"]
        wt = r["weight"]
        k = r["scale"]
        if not wt:
            return base
        if r["form"] == "replace":
            return base + wt * (mat[name][k] - mat["old_proxy"][k])
        return (1.0 - wt) * base + wt * mat[name][k]

    emat = {name: [x[select] for x in views] for name, views in scales.items()}
    # A full replacement of the prior ensemble's probit proxy uses coefficient 0.30.
    for name in (
        "independent",
        "proxy-corrected",
        "agreement",
        "E155-only",
        "E125b-only",
    ):
        for form in ("replace", "add"):
            for k in (0, 1):
                for weight in (0.1, 0.2, 0.3, 0.5):
                    r = dict(name=name, form=form, scale=k, weight=weight)
                    r["early"] = float(score(ens, ey, apply(base, emat, r)).mean())
                    trial.append(r)
    picked = max(trial, key=lambda x: x["early"])
    forced = max(trial[1:], key=lambda x: x["early"])
    report.update(selected=picked, best_nonzero=forced, trials=trial)
    print("selection", picked, "forced", forced, flush=True)
    for recipe in (picked, forced):
        nm = recipe["name"]
        if nm in report["blends"]:
            continue
        forecasts = {}
        for mode, base in controls.items():
            s = apply(base, scales, recipe).astype("f4", copy=False)
            masks = {"early": early, "late": late}
            if mode == "oof":
                masks["all"] = everyone
            forecasts[mode] = assess(s, base, masks)
            np.save(OUT / f"blend-{nm}-{mode}-val.npy", s)
        report["blends"][nm] = forecasts
        print(nm, forecasts["temporal"]["late"], forecasts["oof"]["all"], flush=True)
    _, to, tn, tg = layout("test")
    ds = predictions("test")
    tm = {nm: transformed(x, to, tn, tg) for nm, x in ds.items()}
    base = np.load(ref / "reference-test.npy")
    for recipe in (picked, forced):
        nm = recipe["name"]
        test = apply(base, tm, recipe).astype("f4", copy=False)
        assert np.isfinite(test).all() and test.shape == (2_904_806,)
        path = OUT / f"blend-{nm}-test.npy"
        np.save(path, test)
        report["blends"][nm]["test_sha256"] = digest(path)
    report["nonzero_submission"] = release_nonzero(forced)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
