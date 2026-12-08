"""Fit raw and augmented click baselines on exactly the same source contrasts as the latent experts."""

import json
from pathlib import Path
import numpy as np
import polars as pl
import torch

from experiments.target_040 import validation
from experiments.target_040.dec04_ensemble.mixer import layout
from experiments.target_040.dec04_readout.ridge import (
    CACHE,
    FLAT,
    bootstrap,
    digest,
    score,
    zscore,
)
from experiments.target_040.fdx_pilot import blend
from .covis import base, GRID
from .model import OUT, Experts, Panel, features


def coefs():
    d = Panel("train")
    tt = d.metadata["timestamp"].to_numpy()
    u = d.metadata["user_id"].to_numpy()
    t0, t1 = np.quantile(tt, [0.70, 0.85], method="lower")
    past, mid, future = tt <= t0, (tt > t0) & (tt <= t1), tt > t1
    past &= ~np.isin(u, np.unique(u[(mid | future) & (u > 0)]))
    mid &= ~np.isin(u, np.unique(u[future & (u > 0)]))
    rng = np.random.default_rng(20261205)
    for _ in range(7):
        rng.permutation(np.flatnonzero(past))
    m = Experts(d.q.shape[1])
    m.load_state_dict(torch.load(OUT / "experts.pt", weights_only=True))
    xx = features(m, d, np.flatnonzero(mid))
    n = d.n[mid]
    mask = np.repeat(mid, d.n)
    raw = d.x[mask].reshape(len(xx), -1).astype("f4")
    a = np.column_stack([raw, xx[:, 1], xx])
    y, p = d.y[mask], d.pos[mask]
    i = []
    j = []
    weight = []
    for o, nn in zip(n.cumsum() - n, n, strict=True):
        ids = np.arange(o, o + nn)
        pp = ids[y[ids] > 0]
        ng = ids[y[ids] == 0]
        if len(ng) == 0:
            continue
        for ip in pp:
            dd = np.abs(np.log1p(p[ng]) - np.log1p(p[ip]))
            candidates = ng[np.argpartition(dd, min(11, len(ng) - 1))[:12]]
            neg = rng.choice(candidates, size=3)
            i.extend([ip] * 3)
            j.extend(neg)
            weight.extend([1.0 / (3 * len(pp))] * 3)
    v = a[i] - a[j]
    w = np.asarray(weight, "f4")
    result = {}
    for name, col in {
        "raw": slice(0, 49),
        "stream": slice(49, None),
        "joint": slice(None),
    }.items():
        x = np.ascontiguousarray(v[:, col])
        gram = x.T @ (w[:, None] * x)
        coef = np.linalg.solve(
            gram + 0.25 * np.diag(np.maximum(np.diag(gram), 1.0)), 2 * (x.T @ w)
        ).astype("f4")
        if name == "stream":
            np.testing.assert_allclose(
                coef, np.load(OUT / "source-click.npy"), rtol=1.0e-4, atol=1.0e-5
            )
        result[name] = coef
    return result, len(w)


def inference(split, weights):
    d = Panel(split)
    stream = np.load(OUT / f"{split}-features.npy", mmap_mode="r")
    copy = np.empty((len(stream), 3), "f4")
    for s in range(0, len(stream), 32768):
        lo = slice(s, s + 32768)
        x = stream[lo, :-1]
        r = np.column_stack([d.x[lo].reshape(len(x), -1).astype("f4"), x[:, 1]])
        copy[lo] = np.column_stack(
            [
                r @ weights["raw"],
                stream[lo, -1],
                np.column_stack([r, x]) @ weights["joint"],
            ]
        )
    assert np.isfinite(copy).all()
    np.save(OUT / f"{split}-source-controls.npy", copy)
    return copy


def main():
    torch.set_num_threads(1)
    w, count = coefs()
    np.savez(OUT / "source-control-weights.npz", **w)
    q = inference("val", w)
    qt = inference("test", w)
    f, _, n, g = layout("val")
    _, _, nt, _ = layout("test")
    y = np.load(FLAT / "val/cand_target.npy")
    u, fi, t = [f[k].to_numpy() for k in ("user_id", "feed_id", "timestamp")]
    e = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    er = e[g]
    x = np.column_stack([np.clip(zscore(q[:, j], n), -4, 4) for j in range(3)])
    tx = np.column_stack([np.clip(zscore(qt[:, j], nt), -4, 4) for j in range(3)])
    by = {}
    for nm in ("ep2", "covis-source", "covis-ensemble", "old-e125", "full-fdx"):

        def get(kind):
            split = "test" if kind == "test" else "val"
            ns = nt if kind == "test" else n
            if nm in ("ep2", "covis-source", "covis-ensemble"):
                return base(nm, kind, ns)
            if nm == "full-fdx":
                return zscore(np.load(CACHE / "fdx-pilot-all" / f"fdx-{split}.npy"), ns)
            return zscore(
                np.load(CACHE / "dec04_neural/e125" / f"source-{split}.npy"), ns
            )

        aaa = get("temporal")[er]
        res = {}
        for i, k in enumerate(("raw", "stream", "joint")):
            dd = zscore(aaa + x[er, i], n[e]) - aaa
            grid = {
                alpha: float(score(n[e], y[er], aaa + alpha * dd).mean())
                for alpha in GRID
            }
            res[k] = {"alpha": max(grid, key=grid.get), "early": max(grid.values())}
        chosen = max(res, key=lambda k: res[k]["early"])
        for kind, mask in (
            ("oof", np.ones(len(n), bool)),
            ("temporal", late),
            ("test", None),
        ):
            a = get(kind)
            tv = kind == "test"
            xx = tx if tv else x
            ns = nt if tv else n
            values = {}
            for i, k in enumerate(("raw", "stream", "joint")):
                zz = a + res[k]["alpha"] * (zscore(a + xx[:, i], ns) - a)
                if k == chosen:
                    np.save(OUT / f"control-{nm}-{kind}.npy", zz)
                if not tv:
                    values[k] = score(n, y, zz)[mask]
                    res[k][kind] = float(values[k].mean())
            if not tv:
                for k, v in values.items():
                    dv = v - values["raw"]
                    res[k][kind + "_vs_raw"] = {
                        "delta": float(dv.mean()),
                        "ci95": bootstrap(dv, u[mask], fi[mask], 20261204),
                    }
        by[nm] = {"selected": chosen, "arms": res}
        print(
            nm,
            chosen,
            {k: round(s["oof"] - res["raw"]["oof"], 6) for k, s in res.items()},
            flush=True,
        )
    data = {
        "source_click_pairs": count,
        "source_continuous_basis": 48,
        "raw_dims": 49,
        "stream_dims": 22,
        "joint_dims": 71,
        "experiments": by,
        "score_sha256": digest(OUT / "test-source-controls.npy"),
    }
    promote_covis(data)
    Path(__file__).with_name("source-control-results.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )


def promote_covis(data):
    f, _, n, g = layout("val")
    tf, _, nt, tg = layout("test")
    u, fi, t = [f[k].to_numpy() for k in ("user_id", "feed_id", "timestamp")]
    y = np.load(FLAT / "val/cand_target.npy")
    official, sig = validation.organizer_scorer(CACHE / "baseline.zip")
    data["promoted"] = {
        "signature": sig,
        "base": "covis-source",
        "source_arm": data["experiments"]["covis-source"]["selected"],
    }
    for k, m in (("oof", np.ones(len(n), bool)), ("temporal", t > validation.TUNE_END)):
        s = np.load(OUT / f"control-covis-source-{k}.npy")
        original = base("covis-source", k, n)
        rr = m[g]
        value = official(
            pl.DataFrame({"feed_id": fi[g[rr]], "target": y[rr], "score": s[rr]})
        )["ndcg"]
        model = score(n, y, s)[m]
        ref = score(n, y, original)[m]
        np.testing.assert_allclose(value, model.mean(), rtol=0.0, atol=1.0e-10)
        delta = model - ref
        data["promoted"][k] = {
            "ndcg": value,
            "baseline": float(ref.mean()),
            "delta": float(delta.mean()),
            "ci95": bootstrap(delta, u[m], fi[m], 20261204),
        }
    keys = np.column_stack(
        [tf["feed_id"].to_numpy()[tg], np.load(FLAT / "test/cand_item_id.npy")]
    )
    data["promoted"]["submission"] = blend.serialize_submission(
        OUT / "submission-strict-ep2-covis-raw-click.parquet",
        np.load(OUT / "control-covis-source-test.npy"),
        keys,
        blend.TEMPLATE,
    )


if __name__ == "__main__":
    main()
