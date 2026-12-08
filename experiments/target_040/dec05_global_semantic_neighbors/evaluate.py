"""Measure generalization to cold candidate IDs without selecting on the late outcomes."""

import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_global_history_tree.features import ARMS, OUT as EXACT
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .features import NAMES, OUT
from .train import MODES


def run():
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
        cold={},
        extra_feature_importance={},
    )
    exact = np.load(EXACT / "val-true.npy", mmap_mode="r")
    cold = exact[:, 3] == 0
    warmclick = np.maximum.reduceat((~cold) & (y > 0), off)
    coldonly = ~warmclick
    cold_pos = cold & (y > 0)
    cold_neg = cold & (y == 0)
    pos_count = np.add.reduceat(cold_pos, off)
    neg_count = np.add.reduceat(cold_neg, off)
    contrasted = (pos_count > 0) & (neg_count > 0)
    gap = {}
    for mode in MODES:
        soft = np.load(OUT / f"val-{mode}.npy", mmap_mode="r")
        covered = soft[:, 2] > 0
        rep["cold"][mode] = dict(
            cold_candidates=int(cold.sum()),
            cold_with_support=int((cold & covered).sum()),
            cold_clicks=int((cold & (y > 0)).sum()),
            cold_clicks_with_support=int((cold & covered & (y > 0)).sum()),
            cold_clicks_with_cos50=int((cold & (soft[:, 0] >= 0.5) & (y > 0)).sum()),
            feeds_all_clicks_cold={
                k: int((masks[k] & coldonly).sum()) for k in ("all", "late")
            },
        )
        cosine = soft[:, 0].astype("f8")
        gap[mode] = np.add.reduceat(cosine * cold_pos, off) / np.maximum(
            pos_count, 1
        ) - np.add.reduceat(cosine * cold_neg, off) / np.maximum(neg_count, 1)

    r = rep["within_feed_cold_max_cosine_click_gap"] = {}
    for label in ("all", "late"):
        mask = contrasted & masks[label]
        diff = (gap["true"] - gap["shuffled"])[mask]
        r[label] = dict(
            feeds=int(mask.sum()),
            true=float(gap["true"][mask].mean()),
            shuffled=float(gap["shuffled"][mask].mean()),
            difference=float(diff.mean()),
            difference_buyer_ci95=blend.bootstrap(diff, uid[mask], feed[mask], 224061),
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

    def paired(lhs, rhs, select=None):
        def calc(tag):
            m = masks[tag] if select is None else masks[tag] & select
            return blend.pair(lhs[m], rhs[m], uid[m], feed[m])

        return {k: calc(k) for k in ("all", "late")}

    predictions = {}
    for arm in ARMS:
        raw = predictions[arm] = {}
        r = rep["models"][arm] = {}
        b = {}
        importance = rep["extra_feature_importance"][arm] = {}
        for name in ("exact", *MODES):
            p = (
                EXACT / arm / "true-val.npy"
                if name == "exact"
                else OUT / arm / f"{name}-val.npy"
            )
            raw[name] = np.load(p)
            r[name], b[name] = measure(raw[name])
            if name in MODES:
                model = lgb.Booster(model_file=str(OUT / arm / f"{name}.lgb"))
                gains = model.feature_importance(importance_type="gain")
                splits = model.feature_importance(importance_type="split")
                assert tuple(model.feature_name()[-len(NAMES) :]) == NAMES
                importance[name] = {
                    key: dict(
                        relative_gain=float(gain / gains.sum()), splits=int(count)
                    )
                    for key, gain, count in zip(
                        NAMES, gains[-len(NAMES) :], splits[-len(NAMES) :]
                    )
                }
        e = rep["paired"][arm] = {}
        for lhs, rhs in (
            ("true", "exact"),
            ("true", "shuffled"),
            ("shuffled", "exact"),
        ):
            e[lhs + "_minus_" + rhs] = paired(b[lhs], b[rhs])
            e[lhs + "_minus_" + rhs + "_all_clicked_ids_cold"] = paired(
                b[lhs], b[rhs], coldonly
            )
    arm = max(ARMS, key=lambda a: rep["models"][a]["true"]["early_disjoint"])
    rep["early_selected_real_arm"] = arm
    rep["standalone_submission"] = blend.serialize_submission(
        OUT / "global-semantic-standalone.parquet",
        np.load(OUT / arm / "true-test.npy"),
        keys,
        blend.TEMPLATE,
    )
    nn = OUT.parent / "dec05_global_e125"
    neural = np.load(nn / "equal-val.npy")
    by = {}
    for mode in ("exact", *MODES):
        v = 0.5 * neural + 0.25 * sum(normalize(predictions[a][mode], n) for a in ARMS)
        rep["quartets"][mode], by[mode] = measure(v)
    anchor = json.loads((EXACT / "results.json").read_text())["quartets"]["true"]
    np.testing.assert_allclose(
        [rep["quartets"]["exact"][k] for k in ("all", "late")],
        [anchor[k] for k in ("all", "late")],
        rtol=0,
        atol=2e-10,
    )
    for lhs, rhs in (("true", "exact"), ("true", "shuffled"), ("shuffled", "exact")):
        rep["quarter_pairs"][lhs + "_minus_" + rhs] = paired(by[lhs], by[rhs])
        rep["quarter_pairs"][lhs + "_minus_" + rhs + "_all_clicked_ids_cold"] = paired(
            by[lhs], by[rhs], coldonly
        )
    v = 0.5 * neural + 0.25 * sum(normalize(predictions[a]["true"], n) for a in ARMS)
    full = 0.5 * np.load(nn / "equal-test.npy") + 0.25 * sum(
        normalize(np.load(OUT / a / "true-test.npy"), tn) for a in ARMS
    )
    write_array(OUT / "quarter-true-test.npy", full)
    write_array(OUT / "quarter-true-val.npy", v)
    rep["experimental_quarter_submission"] = blend.serialize_submission(
        OUT / "global-semantic-quarter.parquet", full, keys, blend.TEMPLATE
    )
    for path in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(path, rep)
    print(rep["models"], rep["quartets"], flush=True)


if __name__ == "__main__":
    run()
