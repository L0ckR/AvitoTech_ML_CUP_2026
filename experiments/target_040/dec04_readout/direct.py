"""Blend standalone pairwise logits into the historical ensemble; raw FDX is the control."""

import sys
import json

import numpy as np
import polars as pl

from experiments.target_040 import validation
from experiments.target_040.dec04_ensemble.mixer import layout, transformed
from experiments.target_040.dec04_readout.ridge import (
    CACHE,
    FLAT,
    SOURCE,
    bootstrap,
    digest,
    score,
)

PAIR = SOURCE / "pairwise-newton-trust"
OUT = SOURCE / "direct"
WEIGHTS = (0.0, 0.1, 0.25, 0.5)


def inputs(split, stage):
    tag = "test" if split == "test" else f"{stage}-val"
    return (
        np.load(PAIR / f"reference-{tag}.npy"),
        np.load(CACHE / "fdx-pilot-all" / f"fdx-{split}.npy"),
        np.load(PAIR / f"standalone-{tag}.npy"),
    )


def matrices(values, n, cutoff):
    sel = np.repeat(cutoff, n)
    ns = n[cutoff]
    groups = np.repeat(np.arange(len(ns)), ns)
    return [transformed(v[sel], ns.cumsum() - ns, ns, groups) for v in values]


def predict(original, weights, which, mat):
    a = weights["weight"]
    scale = weights["scale"]
    if a == 0:
        return original
    return (1.0 - a) * mat[0][scale] + a * mat[which][scale]


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    f, _, n, _ = layout("val")
    u = f["user_id"].to_numpy()
    fi = f["feed_id"].to_numpy()
    t = f["timestamp"].to_numpy()
    early = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    labels = np.load(FLAT / "val/cand_target.npy")
    allfeeds = np.ones(len(n), bool)
    values = inputs("val", "temporal")
    s = matrices(values, n, early)
    er = np.repeat(early, n)
    cfg = {
        "runs": {},
        "paired_control": "unadapted float32 frozen FDX",
        "source": "reference files saved at readout fitting time",
    }
    for i, method in [(1, "original"), (2, "readout")]:
        trials = []
        for weight in WEIGHTS:
            for scale in (0,) if weight == 0 else (0, 1):
                d = dict(weight=weight, scale=scale)
                scores = predict(values[0][er], d, i, s)
                d["early"] = float(score(n[early], labels[er], scores).mean())
                trials.append(d)
        cfg["runs"][method] = {
            "choice": max(trials, key=lambda t: t["early"]),
            "trials": trials,
            "metrics": {},
        }
    official, cfg["official_sha256"] = validation.organizer_scorer(
        CACHE / "baseline.zip"
    )
    for mode in ("temporal", "oof"):
        vv = inputs("val", mode)
        s = matrices(vv, n, allfeeds)
        base_per = score(n, labels, vv[0])
        control = None
        for i, method in [(1, "original"), (2, "readout")]:
            m = cfg["runs"][method]
            sc = predict(vv[0], m["choice"], i, s)
            per = score(n, labels, sc)
            if control is None:
                control = per
            np.save(OUT / f"{method}-{mode}-val.npy", sc)
            mask = {"early": early, "late": late}
            if mode == "oof":
                mask["all"] = allfeeds
            for name, cut in mask.items():
                idx = np.repeat(cut, n)
                df = pl.DataFrame(
                    {
                        "feed_id": np.repeat(fi[cut], n[cut]),
                        "target": labels[idx],
                        "score": sc[idx],
                    }
                )
                value = official(df)["ndcg"]
                np.testing.assert_allclose(
                    value, per[cut].mean(), atol=1.0e-10, rtol=0.0
                )
                m["metrics"][mode + "-" + name] = {
                    "score": float(value),
                    "delta_vs_reference": float((per - base_per)[cut].mean()),
                    "delta_vs_paired_control": float((per - control)[cut].mean()),
                    "ci_vs_reference": bootstrap(
                        (per - base_per)[cut], u[cut], fi[cut], 20261204
                    ),
                    "ci_vs_paired_control": bootstrap(
                        (per - control)[cut], u[cut], fi[cut], 20261204
                    ),
                }
    (OUT / "validation.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for method, result in cfg["runs"].items():
        print(
            method,
            result["choice"],
            result["metrics"]["temporal-late"],
            result["metrics"]["oof-all"],
            flush=True,
        )


def test():
    cfg = json.loads((OUT / "validation.json").read_text())
    _, _, n, _ = layout("test")
    vv = inputs("test", "")
    s = matrices(vv, n, np.ones(len(n), bool))
    for i, method in [(1, "original"), (2, "readout")]:
        sc = predict(vv[0], cfg["runs"][method]["choice"], i, s)
        assert sc.shape == (2904806,) and np.isfinite(sc).all()
        file = OUT / f"{method}-test.npy"
        np.save(file, sc)
        cfg["runs"][method]["test_sha256"] = digest(file)
    (OUT / "metrics.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    {"fit": run, "test": test}[sys.argv[1]]()
