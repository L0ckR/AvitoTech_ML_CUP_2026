"""Apply the official scorer and buyer-paired intervals after early-only checkpoint selection."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_native_trajectory.evaluate import split_data
from .panel import OUT, json_out
from .train import ARMS


def main():
    val, group, labels, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy().astype("i8")
    tn = test["M"].to_numpy().astype("i8")
    uid, feed = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    masks["early_disjoint"] = clean

    def measure(v, subset):
        vv = {k: masks[k] for k in subset}
        metric, sig = scores.official_report(labels, v, val, group, vv)
        by = ndcg_per_feed(v, y, n.cumsum() - n, n)
        for k, m in vv.items():
            np.testing.assert_allclose(metric[k], by[m].mean(), rtol=0, atol=2e-10)
        return metric, by, sig

    def pair(a, b, k):
        m = masks[k]
        return blend.pair(a[m], b[m], uid[m], feed[m])

    rep = dict(
        training={},
        scores={},
        paired={},
        anchors={},
        selection="Within arm choose best of ten half-epoch checkpoints on the earlier buyer-separated 2052 feeds; reported late held out.",
    )
    per = {}
    zz = {}
    testscore = {}
    for arm in ARMS:
        rep["training"][arm] = json.loads((OUT / arm / "fit.json").read_text())
        for w in ("selected", "last"):
            k = arm + "_" + w
            v = np.load(OUT / arm / f"{w}-val.npy")
            rep["scores"][k], per[k], rep["scorer"] = measure(v, masks)
            if w == "selected":
                zz[arm] = normalize(v, n)
        testscore[arm] = np.load(OUT / arm / "selected-test.npy")
    for w in ("selected", "last"):
        rep["paired"][w] = {
            k: pair(per["archive_" + w], per["current_" + w], k)
            for k in ("all", "early", "late", "early_disjoint")
        }
    chosen = max(ARMS, key=lambda k: rep["scores"][k + "_selected"]["early_disjoint"])
    rep["early_selected_arm"] = chosen
    rep["submission"] = blend.serialize_submission(
        OUT / "source-submission.parquet", testscore[chosen], keys, blend.TEMPLATE
    )
    rows = clean[group]
    ns = n[clean]
    ys = y[rows]
    for fam in ("strict_competitors", "historical"):
        src = OUT.parent / "dec05_gradient/e125"
        a, t, te = [
            normalize(np.load(src / f"{fam}-{tag}.npy"), lengths)
            for tag, lengths in [("oof", n), ("temporal", n), ("test", tn)]
        ]
        anch, base_o, _ = measure(a, ("all",))
        fw, base_t, _ = measure(t, ("late", "early"))
        rep["anchors"][fam] = r = dict(anchor_oof=anch, anchor_forward=fw, arms={})
        for arm in ARMS:
            z = zz[arm]
            weights = (0.0, 0.03125, 0.0625, 0.125, 0.25)
            grid = {
                str(w): float(
                    ndcg_per_feed(
                        (1 - w) * t[rows] + w * z[rows], ys, ns.cumsum() - ns, ns
                    ).mean()
                )
                for w in weights
            }
            best = max(weights, key=lambda x: grid[str(x)])
            oof = (1 - best) * a + best * z
            forward = (1 - best) * t + best * z
            m, co, _ = measure(oof, ("all",))
            f, ct, _ = measure(forward, ("early", "late"))
            rr = r["arms"][arm] = dict(
                weight=best,
                clean_early=grid,
                all=m["all"],
                forward=f,
                paired={
                    "all": pair(co, base_o, "all"),
                    "late": pair(ct, base_t, "late"),
                },
            )
            if (
                arm == chosen
                and best > 0
                and m["all"] > anch["all"]
                and f["late"] > fw["late"]
            ):
                out = (1 - best) * te + best * normalize(testscore[arm], tn)
                rr["submission"] = blend.serialize_submission(
                    OUT / f"{fam}-submission.parquet", out, keys, blend.TEMPLATE
                )
                for tag, v in [("oof", oof), ("temporal", forward), ("test", out)]:
                    write_array(OUT / f"{fam}-{tag}.npy", v)
    json_out(OUT / "results.json", rep)
    json_out(Path(__file__).with_name("results.json"), rep)
    print(rep["scores"], rep["paired"], flush=True)


if __name__ == "__main__":
    main()
