"""Measure the learned graph residual on stronger previously frozen recipes."""

import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import bootstrap, score, zscore
from ..dec04_signal.competition import load
from ..fdx_pilot import blend, verify
from .graph import OUT

# A half-step fixed before seeing either held-out metric.
BETA = 0.5
BASES = {
    "full": (
        "historical",
        HOST / "dec04_ensemble/historical",
        ("oof-val", "temporal-val", "test"),
    ),
    "ep2": (
        "bounded-covis-raw-click",
        HOST / "dec04_streams",
        tuple(f"control-covis-source-{s}" for s in ("oof", "temporal", "test")),
    ),
    "native": (
        "strict-first-native",
        HOST / "dec04_ensemble/strict-first-native",
        ("oof-val", "temporal-val", "test"),
    ),
}


def main(mode):
    base_name, base_dir, files = BASES[mode]
    f, off, n, group = layout("val")
    t, u, ids = (f[k].to_numpy() for k in ("timestamp", "user_id", "feed_id"))
    y = load("val", "cand_target")
    keys = np.column_stack((ids[group], load("val", "cand_item_id")))
    labels = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, group, keys
    )
    official, source_hash = validation.organizer_scorer(C / "baseline.zip")
    folder = OUT / mode
    report = dict(base=base_name, beta=BETA, official_sha256=source_hash, waves={})
    for wave, stage, ix, mask in (
        ("all", "oof", 0, np.ones(len(n), dtype=bool)),
        ("early", "temporal", 1, (t > validation.FIT_END) & (t <= validation.TUNE_END)),
        ("late", "temporal", 1, t > validation.TUNE_END),
    ):
        base = np.load(base_dir / f"{files[ix]}.npy")
        ctrl = np.load(folder / f"control-{stage}-val.npy")
        true = np.load(folder / f"neighbours-{stage}-val.npy")
        null = np.load(folder / f"placebo-{stage}-val.npy")
        predictions = {"base": base}
        base_z = zscore(base, n)
        ctrl_z = zscore(ctrl, n)
        for name, arm in (("neighbours", true), ("placebo", null)):
            predictions[name] = base_z + BETA * (zscore(arm, n) - ctrl_z)
        measures = {}
        for name, p in predictions.items():
            feed_scores = score(n, y, p)[mask]
            data = (
                labels.select("feed_id", "target")
                .with_columns(pl.Series("score", p))
                .filter(mask[group])
            )
            v = official(data)["ndcg"]
            np.testing.assert_allclose(v, feed_scores.mean(), atol=1e-10, rtol=0.0)
            measures[name] = feed_scores
            if name == "neighbours" and wave != "early":
                np.save(folder / f"transfer-{stage}-val.npy", p)
        effect = measures["neighbours"] - measures["base"]
        specific = measures["neighbours"] - measures["placebo"]
        report["waves"][wave] = dict(
            feeds=int(mask.sum()),
            ndcg={k: float(v.mean()) for k, v in measures.items()},
            delta_vs_base=float(effect.mean()),
            ci95=bootstrap(effect, u[mask], ids[mask], 8600),
            delta_vs_placebo=float(specific.mean()),
            ci95_vs_placebo=bootstrap(specific, u[mask], ids[mask], 7700),
        )
    t, _, nt, tg = layout("test")
    test_base = np.load(base_dir / f"{files[2]}.npy")
    test_true = np.load(folder / "neighbours-test.npy")
    test_ctrl = np.load(folder / "control-test.npy")
    test = zscore(test_base, nt) + BETA * (
        zscore(test_true, nt) - zscore(test_ctrl, nt)
    )
    np.save(folder / "transfer-test.npy", test)
    keys = np.column_stack((t["feed_id"].to_numpy()[tg], load("test", "cand_item_id")))
    report["test"] = blend.serialize_submission(
        folder / "transfer-submission.parquet", test, keys, blend.TEMPLATE
    )
    (folder / "transfer.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        mode,
        base_name,
        {k: (r["ndcg"], r["delta_vs_base"]) for k, r in report["waves"].items()},
        flush=True,
    )


if __name__ == "__main__":
    import sys

    for mode in sys.argv[1:] or BASES:
        main(mode)
