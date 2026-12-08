"""Compare a source-fitted additive stack with matched post-hoc controls on the official held-out feeds."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..dec05_global_panel.panel import ARMS
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .source import OUT, BANK, SCALED, OTHER


def run():
    if (OUT / "results.json").exists():
        return
    val, frow, labels, test, keys, masks, clean = split_data()
    vsize = val["M"].to_numpy()
    tsize = test["M"].to_numpy()
    uid = val["user_id"].to_numpy()
    feed = val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    off = vsize.cumsum() - vsize
    rep = dict(
        training=json.loads((OUT / "training.json").read_text()),
        source=json.loads((OUT / "source.json").read_text()),
        primary="mean over arms of z(opposite E125) + tree increment trained atop z(opposite E125) on distinct source buyers; teacher coefficient fixed at 1 for train and inference; position offset used only during training",
        paired={},
        metrics={},
        input_sha256={},
        validation_increment_size={},
        submissions={},
    )
    by = {}
    evaluation = {}
    for tag, n in [("val", vsize), ("test", tsize)]:
        paths = {
            "previous_quarter": BANK / f"quarter-65536-{tag}.npy",
            "networks": SCALED / f"equal-{tag}.npy",
        }
        for a in ARMS:
            paths[f"{a}_teacher"] = SCALED / OTHER[a] / f"{tag}.npy"
            for k in ("plain", "residual"):
                paths[f"{a}_{k}"] = OUT / a / f"{k}-{tag}.npy"
        d = {k: np.load(f) for k, f in paths.items()}
        rep["input_sha256"][tag] = {k: blend.sha256(f) for k, f in paths.items()}
        t = {a: normalize(d[a + "_teacher"], n) for a in ARMS}
        np.testing.assert_array_equal(0.5 * sum(t.values()), d["networks"])
        for a in ARMS:
            d[a + "_posthoc"] = 0.5 * (t[a] + normalize(d[a + "_plain"], n))
            d[a + "_naive_add"] = t[a] + d[a + "_plain"]
            d[a + "_stack"] = t[a] + d[a + "_residual"]
            if tag == "val":
                starts = n.cumsum() - n
                ind = np.repeat(np.arange(len(n)), n)
                o = {}
                for k in ("plain", "residual"):
                    v = d[a + "_" + k].astype("f8")
                    mu = np.add.reduceat(v, starts) / n
                    sd = np.sqrt(np.add.reduceat((v - mu[ind]) ** 2, starts) / n)
                    o[k] = {
                        q: float(np.quantile(sd, x))
                        for q, x in [("q25", 0.25), ("median", 0.5), ("q75", 0.75)]
                    }
                rep["validation_increment_size"][a] = o
        for k in ("posthoc", "naive_add", "stack"):
            d[k] = 0.5 * sum(d[a + "_" + k] for a in ARMS)
        d["matched_trees"] = 0.5 * sum(normalize(d[a + "_plain"], n) for a in ARMS)
        for k in ("posthoc", "stack"):
            write_array(OUT / f"{k}-{tag}.npy", d[k])
        if tag == "val":
            for k, v in d.items():
                if k.endswith("_residual") or k.endswith("_plain"):
                    continue
                official, stamp = scores.official_report(
                    labels,
                    v,
                    val,
                    frow,
                    {
                        "all": masks["all"],
                        "late": masks["late"],
                        "early_disjoint": clean,
                    },
                )
                rep["organizer"] = stamp
                b = ndcg_per_feed(v, y, off, n)
                np.testing.assert_allclose(
                    [official[k] for k in ("all", "late", "early_disjoint")],
                    [b.mean(), b[masks["late"]].mean(), b[clean].mean()],
                    rtol=0,
                    atol=2e-10,
                )
                by[k] = b
                rep["metrics"][k] = official
            old = json.loads((BANK / "results.json").read_text())["metrics"][
                "quarter_65536"
            ]
            np.testing.assert_allclose(
                [rep["metrics"]["previous_quarter"][k] for k in old],
                [old[k] for k in old],
                atol=2e-10,
                rtol=0,
            )
        else:
            evaluation = d
    for lhs, rhs in [
        ("stack", "previous_quarter"),
        ("stack", "posthoc"),
        ("stack", "naive_add"),
        ("stack", "networks"),
        ("posthoc", "previous_quarter"),
        ("posthoc", "matched_trees"),
    ] + [
        (a + "_stack", a + "_" + k)
        for a in ARMS
        for k in ("posthoc", "naive_add", "teacher")
    ]:
        rep["paired"][lhs + "_minus_" + rhs] = {
            k: blend.pair(
                by[lhs][masks[k]], by[rhs][masks[k]], uid[masks[k]], feed[masks[k]]
            )
            for k in ("all", "late")
        }
    for k in ("stack", "posthoc"):
        rep["submissions"][k] = blend.serialize_submission(
            OUT / f"global-source-{k}.parquet", evaluation[k], keys, blend.TEMPLATE
        )
    for p in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(p, rep)
    print(rep["metrics"], rep["submissions"], flush=True)


if __name__ == "__main__":
    run()
