"""Evaluate true global co-visits directly against popularity and chronology-preserving rewiring."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..dec05_global_panel.panel import OUT as TREE
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .features import ARMS, OUT
from .train import MODES


def main():
    val, group, labels, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy().astype("i8")
    off = n.cumsum() - n
    tn = test["M"].to_numpy().astype("i8")
    uid = val["user_id"].to_numpy()
    feed = val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    rep = dict(
        features=json.loads((OUT / "features.json").read_text()),
        models={},
        paired={},
        quartets={},
        quarter_pairs={},
    )

    def measure(v):
        official, signature = scores.official_report(
            labels,
            v,
            val,
            group,
            {"all": masks["all"], "late": masks["late"], "early_disjoint": clean},
        )
        by = ndcg_per_feed(v, y, off, n)
        np.testing.assert_allclose(
            [official[k] for k in ("all", "late", "early_disjoint")],
            [by.mean(), by[masks["late"]].mean(), by[clean].mean()],
            rtol=0,
            atol=2e-10,
        )
        rep["organizer"] = signature
        return official, by

    def paired(lhs, rhs):
        return {
            k: blend.pair(lhs[masks[k]], rhs[masks[k]], uid[masks[k]], feed[masks[k]])
            for k in ("all", "late")
        }

    features = np.load(OUT / "val-true.npy", mmap_mode="r")
    reachable = np.maximum.reduceat(features[:, 0], off) > 0
    rep["feeds_with_covis"] = {
        k: int((masks[k] & reachable).sum()) for k in ("all", "late")
    }
    predictions = {}
    for arm in ARMS:
        preds = predictions[arm] = {}
        reports = rep["models"][arm] = {}
        by = {}
        for name in ("baseline", *MODES):
            path = (
                TREE / f"{arm}-val.npy"
                if name == "baseline"
                else OUT / arm / f"{name}-val.npy"
            )
            preds[name] = np.load(path)
            reports[name], by[name] = measure(preds[name])
        differences = rep["paired"][arm] = {}
        for lhs, rhs in (
            ("pop", "baseline"),
            ("shuffled", "pop"),
            ("true", "baseline"),
            ("true", "pop"),
            ("true", "shuffled"),
        ):
            differences[lhs + "_minus_" + rhs] = paired(by[lhs], by[rhs])
        for name, take in (("reachable", reachable), ("unreachable", ~reachable)):
            differences["true_minus_shuffled_" + name] = {}
            for k in ("all", "late"):
                side = take & masks[k]
                if side.any():
                    differences["true_minus_shuffled_" + name][k] = blend.pair(
                        by["true"][side], by["shuffled"][side], uid[side], feed[side]
                    )
    selection = max(ARMS, key=lambda a: rep["models"][a]["true"]["early_disjoint"])
    rep["early_selected_real_arm"] = selection
    rep["standalone_submission"] = blend.serialize_submission(
        OUT / "global-history-standalone.parquet",
        np.load(OUT / selection / "true-test.npy"),
        keys,
        blend.TEMPLATE,
    )
    nn = OUT.parent / "dec05_global_e125"
    neural = np.load(nn / "equal-val.npy")
    by = {}
    for mode in ("baseline", *MODES):
        v = 0.5 * neural + 0.25 * sum(normalize(predictions[a][mode], n) for a in ARMS)
        rep["quartets"][mode], by[mode] = measure(v)
    old = json.loads((TREE / "quarter.json").read_text())["metrics"]["quarter"]
    np.testing.assert_allclose(
        [rep["quartets"]["baseline"][k] for k in ("all", "late")],
        [old[k] for k in ("all", "late")],
        rtol=0,
        atol=2e-10,
    )
    for lhs, rhs in (
        ("true", "baseline"),
        ("true", "shuffled"),
        ("true", "pop"),
        ("pop", "baseline"),
    ):
        rep["quarter_pairs"][lhs + "_minus_" + rhs] = paired(by[lhs], by[rhs])
    if all(rep["quartets"]["true"][k] > old[k] for k in ("all", "late")):
        full = 0.5 * np.load(nn / "equal-test.npy") + 0.25 * sum(
            normalize(np.load(OUT / a / "true-test.npy"), tn) for a in ARMS
        )
        v = 0.5 * neural + 0.25 * sum(
            normalize(predictions[a]["true"], n) for a in ARMS
        )
        write_array(OUT / "quarter-true-test.npy", full)
        write_array(OUT / "quarter-true-val.npy", v)
        rep["quarter_submission"] = blend.serialize_submission(
            OUT / "global-history-quarter.parquet", full, keys, blend.TEMPLATE
        )
    for path in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(path, rep)
    print(rep["models"], rep["quartets"], flush=True)


if __name__ == "__main__":
    main()
