"""Measure validation clicks only after storing teacher-only choices and held-buyer agreement."""

import argparse
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, layout, transformed
from ..dec04_readout.ridge import bootstrap, score
from ..dec04_signal.competition import load
from ..fdx_pilot import blend, verify
from .fit import consensus, predict, STRICT
from .data import inputs, hidden, DENSITY
from .tokens import OUT, SOURCE


def main(mode):
    folder = OUT / mode
    rep = json.loads((folder / "held.json").read_text())
    model = dict(np.load(folder / "model.npz"))
    f, off, n, g, q, cat, x = inputs("val")
    if mode != "raw":
        x = np.column_stack(
            [
                x,
                hidden(
                    "val",
                    model["tok_mean"],
                    model["tok_scale"],
                    model["tok_proj"],
                    off,
                    n,
                ),
            ]
        )
    pred = predict(x, cat, model)
    del x
    fi = f["feed_id"].to_numpy()
    u = f["user_id"].to_numpy()
    t = f["timestamp"].to_numpy()
    keys = np.column_stack((fi[g], load("val", "cand_item_id")))
    labels = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, keys
    )
    y = labels["target"].to_numpy()
    official, sha = validation.organizer_scorer(C / "baseline.zip")
    rep["official"] = sha
    rep["student_source"] = (
        "E125 epoch 2 on 630241 source train feeds; derived source features on that bounded roster; self teacher is E125 density-covis"
    )
    rep["known_val_buyers_excluded_from_teacher_training"] = True
    rep["waves"] = {}
    density = np.load(DENSITY / "source-val.npy")
    for wave, stage, mask in [
        ("all", "oof", np.full(len(n), True)),
        ("early", "temporal", (t > validation.FIT_END) & (t <= validation.TUNE_END)),
        ("late", "temporal", t > validation.TUNE_END),
    ]:
        base = {
            "e125": np.load(SOURCE / "source-val.npy"),
            "strict": np.load(STRICT / f"control-{stage}-val.npy"),
        }
        out = {"density": density}
        for name, a in base.items():
            src = transformed(a, off, n, g)[1]
            out[name] = a
            for k in rep["arms"]:
                cfg = rep["arms"][k][name]
                d = consensus(pred, k)[:, cfg["index"]]
                out[f"{name}-{k}"] = src + cfg["scale"] * d if cfg["scale"] else a
                if wave != "early":
                    np.save(folder / f"{k}-{name}-{stage}-val.npy", out[f"{name}-{k}"])
        by = {}
        for name, p in out.items():
            per = score(n, y, p)[mask]
            by[name] = per
            data = (
                labels.select("feed_id", "target")
                .with_columns(pl.Series("score", p))
                .filter(mask[g])
            )
            measured = official(data)
            np.testing.assert_allclose(
                measured["ndcg"], per.mean(), atol=1.0e-10, rtol=0.0
            )
            assert measured["groups"] == int(mask.sum())
        stats = dict(ndcg={name: float(v.mean()) for name, v in by.items()}, paired={})
        for name in ("strict", "e125"):
            values = by[f"{name}-external"]
            for ctrl in (name, f"{name}-self", "density"):
                delta = values - by[ctrl]
                stats["paired"][f"{name}-external_vs_{ctrl}"] = dict(
                    delta=float(delta.mean()),
                    ci95=bootstrap(delta, u[mask], fi[mask], 86842),
                )
        rep["waves"][wave] = stats
        print(mode, wave, stats["ndcg"], flush=True)
    ttab, _, nt, tg = layout("test")
    test_keys = np.column_stack(
        (ttab["feed_id"].to_numpy()[tg], load("test", "cand_item_id"))
    )
    rep["submissions"] = {}
    for name in ("e125", "strict"):
        p = np.load(folder / f"external-{name}-test.npy")
        rep["submissions"][name] = blend.serialize_submission(
            folder / f"submission-external-{name}.parquet", p, test_keys, blend.TEMPLATE
        )
    (folder / "results.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(mode, rep["submissions"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("raw", "tokens", "focus"))
    main(p.parse_args().mode)
