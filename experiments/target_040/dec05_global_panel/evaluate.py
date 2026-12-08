"""Re-score the two actual global-panel comparisons with the organizer's metric."""

import argparse
import json
from pathlib import Path
import numpy as np
import lightgbm as lgb
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_exposure import fit
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from .panel import OUT, STORE


def run(mode):
    old = mode == "cached"
    folder = STORE if old else OUT
    models = (
        ("uniform", "adapted", "uniform_corrected", "corrected")
        if old
        else ("uniform-8k", "adapted-8k", "uniform", "adapted")
    )
    pairs = (
        (
            ("adapted", "uniform"),
            ("corrected", "uniform_corrected"),
            ("corrected", "adapted"),
            ("uniform_corrected", "uniform"),
        )
        if old
        else (
            ("adapted", "uniform"),
            ("adapted-8k", "uniform-8k"),
            ("adapted", "adapted-8k"),
            ("uniform", "uniform-8k"),
        )
    )
    val, g, labels, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy().astype("i8")
    uid = val["user_id"].to_numpy()
    feed = val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    rep = dict(
        mode=mode,
        models={},
        paired={},
        benchmark={},
        waves=dict(
            all=len(n),
            late=int(masks["late"].sum()),
            early_buyer_disjoint=int(clean.sum()),
        ),
    )
    per = {}
    for arm in models:
        v = np.load(folder / f"{arm}-val.npy")
        per[arm] = ndcg_per_feed(v, y, n.cumsum() - n, n)
        result, sig = scores.official_report(
            labels,
            v,
            val,
            g,
            {"all": masks["all"], "late": masks["late"], "early_disjoint": clean},
        )
        np.testing.assert_allclose(
            [result["all"], result["late"], result["early_disjoint"]],
            [per[arm].mean(), per[arm][masks["late"]].mean(), per[arm][clean].mean()],
            atol=2e-10,
            rtol=0,
        )
        if old:
            prev = json.loads((folder / "source.json").read_text())[arm]
            assert prev["rounds"] == 96
            np.testing.assert_allclose(
                [result["all"], result["late"]],
                [prev["selected"]["all"], prev["selected"]["late"]],
                rtol=0,
                atol=2e-10,
            )
            # Verify predictions against actual serialized models and the correct row ordering on both splits.
            for s in ("val", "test"):
                sf = fit.OUT / s
                names = json.loads((sf / "info.json").read_text())
                sx = np.load(sf / "x.npy", mmap_mode="r")
                ix = np.random.default_rng(9831).choice(len(sx), 2048, replace=False)
                guess = lgb.Booster(model_file=str(folder / f"{arm}.lgb")).predict(
                    fit.prepare_x(sx, names, ix), num_iteration=96, num_threads=2
                )
                actual = np.load(folder / f"{arm}-{s}.npy", mmap_mode="r")[ix]
                np.testing.assert_allclose(guess, actual, atol=1e-6, rtol=1e-6)
        rep["models"][arm] = result
        rep["organizer"] = sig

    def paired(a, b, k):
        m = masks[k]
        return blend.pair(a[m], b[m], uid[m], feed[m])

    for a, b in pairs:
        rep["paired"][a + "_minus_" + b] = {
            k: paired(per[a], per[b], k) for k in ("all", "late")
        }
    eligible = models if old else ("uniform", "adapted")
    chosen = max(eligible, key=lambda a: rep["models"][a]["early_disjoint"])
    rep["chosen"] = chosen
    for k, tag in (("all", "oof"), ("late", "temporal")):
        path = (
            OUT.parent
            / "dec04_native/panel-density160/covis/comparison"
            / f"strict_gradient-{tag}.npy"
        )
        sc = ndcg_per_feed(np.load(path), y, n.cumsum() - n, n)
        rep["benchmark"][k] = dict(
            old_separate_strict_cohort=float(sc[masks[k]].mean()),
            chosen_minus_benchmark=paired(per[chosen], sc, k),
        )
    path = OUT / f"{mode}-global-source-submission.parquet"
    rep["submission"] = blend.serialize_submission(
        path, np.load(folder / f"{chosen}-test.npy"), keys, blend.TEMPLATE
    )
    rep["selection"] = (
        "Cached compares four real 32768-source arms; nested compares the two 16384-source arms. Choose highest earlier buyer-separated 2052-feed NDCG. Benchmark is the distinct previous source roster, scores are never mixed."
    )
    for p in (OUT / f"{mode}.json", Path(__file__).with_name(f"{mode}.json")):
        json_out(p, rep)
    print(rep["models"], rep["chosen"], rep["submission"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("cached", "nested"))
    run(p.parse_args().mode)
