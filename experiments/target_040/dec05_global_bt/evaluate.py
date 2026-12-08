"""Organizer scores, paired factorial contrasts, and source-only sampled-pair submissions."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..dec05_global_panel.panel import OUT as GLOBAL
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .train import ARMS, MODES, OUT


def main():
    val, group, labels, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy().astype("i8")
    off = n.cumsum() - n
    tn = test["M"].to_numpy().astype("i8")
    uid = val["user_id"].to_numpy()
    feed = val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    names = [f"{mode}-{kind}" for mode in MODES for kind in ("base", "offset")]
    rep = dict(
        training={a: json.loads((OUT / a / "train.json").read_text()) for a in ARMS},
        global_roster=json.loads((GLOBAL / "panel.json").read_text()),
        models={},
        paired={},
        ensemble={},
        protocol="Exact 2x2 at fixed 96 trees, identical positives and per-slate weight across pair samplers. Inside each sampler, positions only appear as a fixed separate calibration term in the training likelihood, identical pairs with and without correction. Early selection on 2052 buyer-disjoint feeds. All 14423 and late 4811 scored with no positional term and no target-fitted weights.",
    )
    per = {}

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

    data = {}
    for arm in ARMS:
        area = OUT / arm
        record = rep["models"][arm] = {}
        effect = rep["paired"][arm] = {}
        by = per[arm] = {}
        preds = data[arm] = {}
        for name in ["lambdarank", *names]:
            p = (
                GLOBAL / f"{arm}-val.npy"
                if name == "lambdarank"
                else area / f"{name}-val.npy"
            )
            preds[name] = np.load(p)
            record[name], by[name] = measure(preds[name])
        for mode in MODES:
            effect[f"{mode}_offset_minus_base"] = paired(
                by[f"{mode}-offset"], by[f"{mode}-base"]
            )
        for kind in ("base", "offset"):
            effect[f"near_minus_uniform_{kind}"] = paired(
                by[f"adjacent_pairs-{kind}"], by[f"uniform_pairs-{kind}"]
            )
        for name in names:
            effect[f"{name}_minus_lambdarank"] = paired(by[name], by["lambdarank"])
        effect["interaction_offset_effect_near_minus_uniform"] = paired(
            by["adjacent_pairs-offset"] - by["adjacent_pairs-base"],
            by["uniform_pairs-offset"] - by["uniform_pairs-base"],
        )
    rep["paired"]["adapted_minus_uniform"] = {
        name: paired(per["adapted"][name], per["uniform"][name]) for name in names
    }
    chosen_arm, chosen = max(
        ((a, s) for a in ARMS for s in names),
        key=lambda q: rep["models"][q[0]][q[1]]["early_disjoint"],
    )
    rep["early_chosen"] = [chosen_arm, chosen]
    standalone = np.load(OUT / chosen_arm / f"{chosen}-test.npy")
    rep["standalone_submission"] = blend.serialize_submission(
        OUT / "global-bt-standalone.parquet", standalone, keys, blend.TEMPLATE
    )
    nn = GLOBAL.parent / "dec05_global_e125"
    neural = np.load(nn / "equal-val.npy")
    ef = rep["ensemble"]
    ef["forms"] = {}
    # Predeclared retained neural half and equal two tree slots from the same BT form.
    # Choose the tree form on earlier feeds only; those selection metrics are reported separately.
    base = np.load(GLOBAL / "global-four-quarter-val.npy")
    ef["old_quarter"], reference = measure(base)
    bydest = {}
    for name in names:
        blendval = 0.5 * neural + 0.25 * sum(normalize(data[a][name], n) for a in ARMS)
        ef["forms"][name], bydest[name] = measure(blendval)
    choice = max(names, key=lambda s: ef["forms"][s]["early_disjoint"])
    ef["early_chosen_form"] = choice
    ef["chosen_minus_old_quarter"] = paired(bydest[choice], reference)
    if all(
        ef["forms"][choice][m] > ef["old_quarter"][m]
        for m in ("all", "late", "early_disjoint")
    ):
        v = 0.5 * neural + 0.25 * sum(normalize(data[a][choice], n) for a in ARMS)
        full = 0.5 * np.load(nn / "equal-test.npy") + 0.25 * sum(
            normalize(np.load(OUT / a / f"{choice}-test.npy"), tn) for a in ARMS
        )
        write_array(OUT / "global-bt-neural-val.npy", v)
        write_array(OUT / "global-bt-neural-test.npy", full)
        ef["submission"] = blend.serialize_submission(
            OUT / "global-bt-neural.parquet", full, keys, blend.TEMPLATE
        )
    for p in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(p, rep)
    print(rep["models"], rep["early_chosen"], ef, flush=True)


if __name__ == "__main__":
    main()
