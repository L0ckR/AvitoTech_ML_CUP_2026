"""Combine the frozen source click score with strict E125 epoch 2 and bounded co-visits."""

import json
from pathlib import Path
import numpy as np
import polars as pl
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
from .model import HOST, OUT

OUTDIR = OUT / "covis"
NEURAL = HOST / "dec04_neural/e125-checkpoints"
COVIS = HOST / "dec04_bounded_covis/readout"
SOURCES = ("ep2", "covis-source", "covis-ensemble", "covis-pair")
GRID = (0.0, 0.05, 0.15, 0.4, 1.0)


def base(name, kind, n):
    if name == "ep2":
        p = NEURAL / ("source-test.npy" if kind == "test" else "source-val.npy")
    else:
        p = COVIS / f"e125-{name.split('-')[1]}-{kind}.npy"
    return zscore(np.load(p), n)


def main():
    OUTDIR.mkdir(exist_ok=True, parents=True)
    f, _, n, g = layout("val")
    tf, _, nt, tg = layout("test")
    y = np.load(FLAT / "val/cand_target.npy")
    t, u, fi = [f[k].to_numpy() for k in ("timestamp", "user_id", "feed_id")]
    early = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    er = early[g]
    x = np.clip(
        zscore(np.load(OUT / "val-features.npy", mmap_mode="r")[:, -1], n), -4, 4
    )
    tx = np.clip(
        zscore(np.load(OUT / "test-features.npy", mmap_mode="r")[:, -1], nt), -4, 4
    )
    official, sig = validation.organizer_scorer(CACHE / "baseline.zip")
    keys = np.column_stack(
        [tf["feed_id"].to_numpy()[tg], np.load(FLAT / "test/cand_item_id.npy")]
    )
    report = {
        "organizer_sha256": sig,
        "selection": "temporal early only; chronological late untouched",
        "models": {},
        "alpha_grid": GRID,
    }

    def read(name, kind, ns):
        if name != "covis-pair":
            return base(name, kind, ns)
        return zscore(
            (1 - pair_w) * base("covis-source", kind, ns)
            + pair_w * base("covis-ensemble", kind, ns),
            ns,
        )

    b0, b1 = [base(k, "temporal", n)[er] for k in SOURCES[1:3]]
    pg = {
        w: float(score(n[early], y[er], (1 - w) * b0 + w * b1).mean())
        for w in (0.0, 0.25, 0.5, 0.75, 1.0)
    }
    pair_w = max(pg, key=pg.get)
    report["pair_base"] = {"early": pg, "ensemble_weight": pair_w}
    for ref in SOURCES:
        a = read(ref, "temporal", n)
        aa = a[er]
        dd = zscore(aa + x[er], n[early]) - aa
        grid = {w: float(score(n[early], y[er], aa + w * dd).mean()) for w in GRID}
        w = max(grid, key=grid.get)
        rec = {"early": grid, "selected_alpha": w, "selected_early": grid[w]}
        for k, mask in (
            ("temporal", late),
            ("oof", np.ones(len(n), bool)),
            ("test", None),
        ):
            test = k == "test"
            ns = nt if test else n
            a = read(ref, k, ns)
            z = (a + w * (zscore(a + (tx if test else x), ns) - a)).astype("f4")
            assert np.isfinite(z).all()
            dst = OUTDIR / f"{ref}-{k}.npy"
            np.save(dst, z)
            if test:
                rec["test_sha256"] = digest(dst)
                continue
            per = score(ns, y, z)[mask]
            before = score(ns, y, a)[mask]
            dv = per - before
            rr = mask[g]
            check = official(
                pl.DataFrame({"feed_id": fi[g[rr]], "target": y[rr], "score": z[rr]})
            )["ndcg"]
            np.testing.assert_allclose(check, per.mean(), rtol=0.0, atol=1e-10)
            rec[k] = {
                "baseline": float(before.mean()),
                "score": check,
                "delta": float(dv.mean()),
                "ci95": bootstrap(dv, u[mask], fi[mask], 20261204),
            }
        report["models"][ref] = rec
        print(ref, w, rec["oof"], rec["temporal"], flush=True)
    winner = max(SOURCES, key=lambda nm: report["models"][nm]["selected_early"])
    report["winner"] = winner
    report["submission"] = blend.serialize_submission(
        OUTDIR / "submission-strict-e125-covis-streams.parquet",
        np.load(OUTDIR / f"{winner}-test.npy"),
        keys,
        blend.TEMPLATE,
    )
    report["source_click_submission"] = blend.serialize_submission(
        OUTDIR / "submission-strict-ep2-covis-source-click.parquet",
        np.load(OUTDIR / "covis-source-test.npy"),
        keys,
        blend.TEMPLATE,
    )
    Path(__file__).with_name("covis-results.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
