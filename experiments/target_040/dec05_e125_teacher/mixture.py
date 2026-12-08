"""Blend the distilled absolute ranks with a frozen strict ranker; choose on test-dev only."""

import argparse
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, layout, transformed
from ..dec04_readout.ridge import bootstrap, score
from ..dec04_signal.competition import load
from ..dec04_token_distill.distill import rank_stats
from ..fdx_pilot import blend, verify
from .fit import DONOR, STRICT, head_agreement
from .data import DENSITY
from .tokens import OUT

ALPHA = (0, 0.125, 0.25, 0.5, 0.75, 1.0)


def combine(base, student, reference, weight, contrast):
    if contrast:
        return base + weight * (student - reference)
    return (1 - weight) * base + weight * student


def weights(mode, contrast=False):
    kind = "contrast" if contrast else "mix"
    folder = OUT / mode
    assert (folder / "held.json").is_file()
    f, off, n, g = layout("test")
    strict = np.load(STRICT / "control-test.npy")
    bs = transformed(strict, off, n, g)
    with np.load(DONOR / "test-buyer-partition.npz") as s:
        dev, held = s["dev"], s["held"]
    yd = np.load(DONOR / "donors.npy").mean(1)
    own = transformed(np.load(DENSITY / "source-test.npy"), off, n, g)[1]
    d, h = dev[g], held[g]
    rep = {
        "method": "within-slate blend of absolute student and strict rankings, teacher-only selection",
        "arms": {},
    }
    against = (
        transformed(np.load(folder / "self-e125-test.npy"), off, n, g)
        if contrast
        else bs
    )
    if contrast:
        rep["method"] = (
            "strict plus external-student minus self-student, teacher-only selection"
        )
    for teacher, y in [("self", own), ("external", yd)]:
        student = np.load(folder / f"{teacher}-e125-test.npy")
        ss = transformed(student, off, n, g)
        best = (-np.inf, 0, 0.0)
        records = []
        for j in (0, 1):
            for w in ALPHA:
                val = combine(bs[j][d], ss[j][d], against[j][d], w, contrast)
                v = (
                    head_agreement(val, y[d], n[dev])
                    if mode == "focus"
                    else rank_stats(val, y[d], n[dev])["spearman"]
                )
                records.append((j, w, v))
                if v > best[0]:
                    best = v, j, w
        v, j, w = best
        p = strict if w == 0 else combine(bs[j], ss[j], against[j], w, contrast)
        rep["arms"][teacher] = dict(
            scale=w,
            transform=("z", "probit")[j],
            index=j,
            dev=v,
            grid=records,
            held_consensus=rank_stats(p[h], yd[h], n[held]),
            held_self=rank_stats(p[h], own[h], n[held]),
        )
        np.save(folder / f"{teacher}-strict-{kind}-test.npy", p)
    (folder / f"{kind}-selection.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(
        mode,
        [
            (k, v["transform"], v["scale"], v["dev"], v["held_consensus"]["spearman"])
            for k, v in rep["arms"].items()
        ],
        flush=True,
    )


def evaluate(mode, contrast=False):
    kind = "contrast" if contrast else "mix"
    folder = OUT / mode
    rep = json.loads((folder / f"{kind}-selection.json").read_text())
    f, off, n, g = layout("val")
    fi = f["feed_id"].to_numpy()
    user = f["user_id"].to_numpy()
    ts = f["timestamp"].to_numpy()
    keys = np.column_stack((fi[g], load("val", "cand_item_id")))
    labels = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, keys
    )
    y = labels["target"].to_numpy()
    official, receipt = validation.organizer_scorer(C / "baseline.zip")
    rep["official"] = receipt
    rep["waves"] = {}
    for wave, stage, mask in [
        ("all", "oof", np.full(len(n), True)),
        ("early", "temporal", (ts > validation.FIT_END) & (ts <= validation.TUNE_END)),
        ("late", "temporal", ts > validation.TUNE_END),
    ]:
        strict = np.load(STRICT / f"control-{stage}-val.npy")
        bs = transformed(strict, off, n, g)
        against = (
            transformed(np.load(folder / f"self-e125-{stage}-val.npy"), off, n, g)
            if contrast
            else bs
        )
        vals = {"strict": score(n, y, strict)[mask]}
        for k, r in rep["arms"].items():
            st = np.load(folder / f"{k}-e125-{stage}-val.npy")
            j = r["index"]
            w = r["scale"]
            p = (
                strict
                if w == 0
                else combine(
                    bs[j], transformed(st, off, n, g)[j], against[j], w, contrast
                )
            )
            vals[k] = score(n, y, p)[mask]
            data = labels.with_columns(pl.Series("score", p)).filter(mask[g])
            check = official(data)["ndcg"]
            np.testing.assert_allclose(check, vals[k].mean(), atol=1.0e-10, rtol=0.0)
            if wave != "early":
                np.save(folder / f"{k}-strict-{kind}-{stage}-val.npy", p)
        rr = dict(ndcg={k: float(v.mean()) for k, v in vals.items()}, paired={})
        for control in ("strict", "self"):
            d = vals["external"] - vals[control]
            rr["paired"][control] = dict(
                delta=float(d.mean()), ci95=bootstrap(d, user[mask], fi[mask], 64827)
            )
        rep["waves"][wave] = rr
    t, _, _, tg = layout("test")
    tk = np.column_stack([t["feed_id"].to_numpy()[tg], load("test", "cand_item_id")])
    p = np.load(folder / f"external-strict-{kind}-test.npy")
    rep["test"] = blend.serialize_submission(
        folder
        / (
            "submission-external-strict-contrast.parquet"
            if contrast
            else "submission-external-strict-absolute.parquet"
        ),
        p,
        tk,
        blend.TEMPLATE,
    )
    (folder / f"{kind}.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(
        mode, [(k, v["ndcg"], v["paired"]) for k, v in rep["waves"].items()], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("raw", "tokens", "focus"))
    p.add_argument("step", choices=("select", "evaluate"))
    p.add_argument("--contrast", action="store_true")
    args = p.parse_args()
    (weights if args.step == "select" else evaluate)(args.mode, args.contrast)
