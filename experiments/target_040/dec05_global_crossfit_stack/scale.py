"""Secondary post-fit audit with the same per-tree scaling as the fixed post-hoc ensemble."""

from pathlib import Path
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..dec05_global_panel.panel import ARMS
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from .source import OUT, SCALED, OTHER


def run():
    val, row, labels, test, keys, masks, early = split_data()
    y = labels["target"].to_numpy()
    f = val["feed_id"].to_numpy()
    u = val["user_id"].to_numpy()
    report = dict(
        comparison="Secondary check specified after the primary readout. Replace both plain tree outputs by residual trees, keeping the previous fixed 25% feed-standardized weight per tree and per net. No tuning or training.",
        metrics={},
        paired={},
    )
    by = {}
    for tag, n in [("val", val["M"].to_numpy()), ("test", test["M"].to_numpy())]:

        def predictions(mode):
            return 0.25 * sum(
                normalize(np.load(SCALED / OTHER[a] / f"{tag}.npy"), n)
                + normalize(np.load(OUT / a / f"{mode}-{tag}.npy"), n)
                for a in ARMS
            )

        variants = {
            "same_scale_residual": predictions("residual"),
            "same_scale_plain": predictions("plain"),
            "primary_stack": np.load(OUT / f"stack-{tag}.npy"),
            "primary_posthoc": np.load(OUT / f"posthoc-{tag}.npy"),
        }
        np.testing.assert_array_equal(
            variants["same_scale_plain"], variants["primary_posthoc"]
        )
        if tag == "val":
            off = n.cumsum() - n
            for name, v in variants.items():
                report["metrics"][name], report["organizer"] = scores.official_report(
                    labels,
                    v,
                    val,
                    row,
                    {
                        "all": masks["all"],
                        "late": masks["late"],
                        "early_disjoint": early,
                    },
                )
                by[name] = ndcg_per_feed(v, y, off, n)
                np.testing.assert_allclose(
                    [
                        by[name].mean(),
                        by[name][masks["late"]].mean(),
                        by[name][early].mean(),
                    ],
                    [
                        report["metrics"][name][k]
                        for k in ("all", "late", "early_disjoint")
                    ],
                    rtol=0,
                    atol=2e-10,
                )
            for k in ("primary_stack", "primary_posthoc"):
                report["paired"][k] = {
                    t: blend.pair(
                        by["same_scale_residual"][masks[t]],
                        by[k][masks[t]],
                        u[masks[t]],
                        f[masks[t]],
                    )
                    for t in ("all", "late")
                }
        else:
            report["test"] = dict(
                feeds=len(n),
                rows=len(variants["same_scale_residual"]),
                ranking=blend.test_changes(
                    variants["same_scale_residual"],
                    variants["primary_posthoc"],
                    np.repeat(np.arange(len(n)), n),
                    n,
                    keys[:, 1],
                ),
                all_finite=bool(np.isfinite(variants["same_scale_residual"]).all()),
            )
    for p in (
        OUT / "scale-diagnostic.json",
        Path(__file__).with_name("scale-diagnostic.json"),
    ):
        json_out(p, report)
    print(report, flush=True)


if __name__ == "__main__":
    run()
