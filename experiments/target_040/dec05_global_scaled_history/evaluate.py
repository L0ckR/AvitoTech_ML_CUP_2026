"""Audit the fixed 64k/64k quartet against the former release and a donor-matched 16k control."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..dec05_global_e125.mixed_scale import SCALED
from ..dec05_global_history_tree.features import OUT as FORMER
from ..dec05_global_panel.panel import ARMS
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .panel import OUT
from .train import SIZES


def run():
    if (OUT / "results.json").exists():
        return
    val, row, labels, test, keys, masks, clean = split_data()
    vsize = val["M"].to_numpy()
    tsize = test["M"].to_numpy()
    uid = val["user_id"].to_numpy()
    feed = val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    off = vsize.cumsum() - vsize
    old = SCALED / "with-history-trees"
    anchor = json.loads((old / "results.json").read_text())["metrics"]["quarter"]
    report = dict(
        panel=json.loads((OUT / "panel.json").read_text()),
        features=json.loads((OUT / "features.json").read_text()),
        training=json.loads((OUT / "training.json").read_text()),
        frozen_protocol="Both E125 inputs and their quarter weights stay fixed across comparisons. Compare former 16k-donor bank, 16k models on replacement donor bank, and 64k models on the same replacement donor bank. No fitting on val.",
        counts=dict(
            all=int(masks["all"].sum()),
            late=int(masks["late"].sum()),
            early_disjoint=int(clean.sum()),
        ),
        metrics={},
        paired={},
        input_file_sha256={},
        submissions={},
    )
    by = {}
    out = {}
    for s, n in (("val", vsize), ("test", tsize)):
        files = {
            "net64": SCALED / f"equal-{s}.npy",
            "previous_quarter": old / f"quarter-{s}.npy",
        }
        for a in ARMS:
            files[f"{a}_previous16"] = FORMER / a / f"true-{s}.npy"
            for k in SIZES:
                files[f"{a}_{k}"] = OUT / f"{a}-{k}/{s}.npy"
        preds = {name: np.load(f) for name, f in files.items()}
        report["input_file_sha256"][s] = {
            name: blend.sha256(f) for name, f in files.items()
        }
        for k in ("previous16", *SIZES):
            tree = 0.5 * sum(normalize(preds[f"{a}_{k}"], n) for a in ARMS)
            q = 0.5 * (tree + preds["net64"])
            if k == "previous16":
                np.testing.assert_array_equal(q, preds["previous_quarter"])
            else:
                preds[f"trees_{k}"] = tree
                preds[f"quarter_{k}"] = q
                write_array(OUT / f"quarter-{k}-{s}.npy", q)
        if s == "val":
            for name, v in preds.items():
                official, signature = scores.official_report(
                    labels,
                    v,
                    val,
                    row,
                    {
                        "all": masks["all"],
                        "late": masks["late"],
                        "early_disjoint": clean,
                    },
                )
                by[name] = b = ndcg_per_feed(v, y, off, n)
                np.testing.assert_allclose(
                    [official[k] for k in ("all", "late", "early_disjoint")],
                    [b.mean(), b[masks["late"]].mean(), b[clean].mean()],
                    rtol=0,
                    atol=2e-10,
                )
                report["metrics"][name] = official
                report["organizer"] = signature
            np.testing.assert_allclose(
                [
                    report["metrics"]["previous_quarter"][k]
                    for k in ("all", "late", "early_disjoint")
                ],
                [anchor[k] for k in ("all", "late", "early_disjoint")],
                rtol=0,
                atol=2e-10,
            )
        else:
            out = preds
    for lhs, rhs in [
        ("quarter_65536", "previous_quarter"),
        ("quarter_65536", "quarter_16384"),
        ("quarter_16384", "previous_quarter"),
        ("quarter_65536", "net64"),
        ("trees_65536", "trees_16384"),
        ("adapted_65536", "uniform_65536"),
    ] + [
        (a + "_" + high, a + "_" + low)
        for a in ARMS
        for high, low in (
            ("65536", "16384"),
            ("16384", "previous16"),
            ("65536", "previous16"),
        )
    ]:
        report["paired"][lhs + "_minus_" + rhs] = {
            k: blend.pair(
                by[lhs][masks[k]], by[rhs][masks[k]], uid[masks[k]], feed[masks[k]]
            )
            for k in ("all", "late")
        }
    chosen = max(
        [f"{a}_65536" for a in ARMS],
        key=lambda name: report["metrics"][name]["early_disjoint"],
    )
    report["early_standalone"] = chosen
    for name, file in (
        ("quarter_65536", "global-64k-history-quarter.parquet"),
        (chosen, "global-64k-history-standalone.parquet"),
    ):
        report["submissions"][name] = blend.serialize_submission(
            OUT / file, out[name], keys, blend.TEMPLATE
        )
    for p in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(p, report)
    print(report["metrics"], report["submissions"], flush=True)


if __name__ == "__main__":
    run()
