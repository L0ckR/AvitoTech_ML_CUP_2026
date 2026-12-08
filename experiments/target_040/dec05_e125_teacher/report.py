"""Consolidate external-teacher agreement and source, self-student and strict NDCG."""

import json
from pathlib import Path
import numpy as np
from ..dec04_ensemble.mixer import layout
from ..dec04_readout.ridge import bootstrap, score
from .. import validation
from ..dec04_signal.competition import load
from ..fdx_pilot import blend
from ..dec04_token_distill.distill import rank_stats
from ..fdx_pilot.blend import midrank
from .fit import DONOR
from .tokens import SOURCE, OUT


def correlations(v, k, n):
    g = np.repeat(np.arange(len(n)), n)
    off = n.cumsum() - n

    def z(a):
        rank = midrank(a, g).astype("f8")
        rank -= np.repeat(np.add.reduceat(rank, off) / n, n)
        rank /= np.repeat(
            np.sqrt(np.add.reduceat(rank * rank, off) / n).clip(0.00001), n
        )
        return rank

    return np.add.reduceat(z(v) * z(k), off) / n


def main():
    d = Path(__file__).parent
    original = json.loads(
        (d.parent / "fdx_transfer/external-20pct/comparison.json").read_text()
    )
    f, off, n, g = layout("test")
    with np.load(DONOR / "test-buyer-partition.npz") as s:
        h = s["held"]
        tr = s["train"]
        dev = s["dev"]
    u = f["user_id"].to_numpy()
    fi = f["feed_id"].to_numpy()
    rep = dict(
        external_donors={
            name: dict(file=p["file"], sha256=p["sha256"])
            for name, p in original["parents"].items()
            if name in ("E155", "E125b")
        },
        train_scope="Local E125 source uses 630241 of 3151208 train feeds. Donor train scope is unknown. The external student fits labels supplied by the two test prediction files.",
        partition=dict(
            teacher_train_feeds=int(tr.sum()),
            teacher_dev_feeds=int(dev.sum()),
            teacher_held_feeds=int(h.sum()),
        ),
        tests=dict(feeds=len(n), rows=len(g)),
        encoder=json.loads((OUT / "test-tokens.json").read_text()),
        arms={},
    )
    viewed = h[g]
    y = np.load(DONOR / "donors.npy")[viewed]
    cons = y.mean(1)
    orig_score = np.load(SOURCE / "source-test.npy")[viewed]
    base = correlations(orig_score, cons, n[h])
    rep["donor_to_donor_held"] = rank_stats(y[:, 0], y[:, 1], n[h])
    rep["base_consensus_held"] = float(base.mean())
    for name in ("raw", "tokens", "focus"):
        folder = OUT / name
        if not (folder / "results.json").exists():
            continue
        src = json.loads((folder / "results.json").read_text())
        arm = dict(
            selection=src["selection"],
            teacher_fit_rows=src["fit_rows"],
            dev_and_held={},
            waves=src["waves"],
            submissions=src["submissions"],
        )
        for key in src["arms"]:
            cfg = src["arms"][key]["e125"]
            a = np.load(folder / f"{key}-e125-test.npy")[viewed]
            vals = correlations(a, cons, n[h])
            delta = vals - base
            arm["dev_and_held"][key] = dict(
                dev_objective=cfg.get("dev_metric", cfg.get("spearman")),
                scale=cfg["scale"],
                architecture=cfg["architecture"],
                held_teacher_agreement=cfg["held"],
                delta_consensus_vs_e125=float(delta.mean()),
                ci95=bootstrap(delta, u[h], fi[h], 19374),
            )
        if (folder / "mix.json").exists():
            arm["strict_absolute_mix"] = json.loads((folder / "mix.json").read_text())
        if (folder / "contrast.json").is_file():
            arm["strict_external_minus_self"] = json.loads(
                (folder / "contrast.json").read_text()
            )
        if name == "focus":
            fv, _, nv, _ = layout("val")
            ts = fv["timestamp"].to_numpy()
            uv = fv["user_id"].to_numpy()
            fids = fv["feed_id"].to_numpy()
            labels = load("val", "cand_target")
            tk = np.column_stack([fi[g], load("test", "cand_item_id")])
            arm["individual_teacher_comparison"] = {}
            for teacher in ("E155", "E125b"):
                one = {}
                for wave, stage, mask in (
                    ("all", "oof", np.full(len(nv), True)),
                    (
                        "early",
                        "temporal",
                        (ts > validation.FIT_END) & (ts <= validation.TUNE_END),
                    ),
                    ("late", "temporal", ts > validation.TUNE_END),
                ):
                    p = np.load(folder / f"{teacher}-e125-{stage}-val.npy")
                    own = np.load(folder / f"self-e125-{stage}-val.npy")
                    v = score(nv, labels, p)[mask]
                    s0 = score(nv, labels, own)[mask]
                    np.testing.assert_allclose(
                        v.mean(),
                        arm["waves"][wave]["ndcg"][f"e125-{teacher}"],
                        atol=1.0e-10,
                        rtol=0.0,
                    )
                    delta = v - s0
                    one[wave] = dict(
                        ndcg=float(v.mean()),
                        delta_vs_self=float(delta.mean()),
                        ci95=bootstrap(delta, uv[mask], fids[mask], 32510),
                    )
                test = np.load(folder / f"{teacher}-e125-test.npy")
                one["test"] = blend.serialize_submission(
                    folder / f"submission-{teacher}-student.parquet",
                    test,
                    tk,
                    blend.TEMPLATE,
                )
                arm["individual_teacher_comparison"][teacher] = one
        rep["arms"][name] = arm
    path = d / "results.json"
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(rep, indent=2) + "\n")
    tmp.replace(path)
    print(rep["partition"], flush=True)
    for k, r in rep["arms"].items():
        print(k, {split: f["ndcg"] for split, f in r["waves"].items()}, flush=True)


if __name__ == "__main__":
    main()
