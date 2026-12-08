"""Secondary equal-quarter comparison against the fixed two-network and mixed-pair ensembles."""

from pathlib import Path
import json
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .panel import ARMS, OUT


def main():
    nn = OUT.parent / "dec05_global_e125"
    val, g, labels, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy().astype("i8")
    tn = test["M"].to_numpy().astype("i8")
    uid, feed = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    rep = dict(
        selection="Secondary after inspection of the constituent metrics, no fitted weights. Each of the two E125 and two LambdaMART receives 0.25 after within-slate z-score. Two-network control uses exactly the published predictions.",
        metrics={},
        paired={},
    )

    def quarter(split, n):
        tree = 0.5 * sum(normalize(np.load(OUT / f"{a}-{split}.npy"), n) for a in ARMS)
        e125 = np.load(nn / f"equal-{split}.npy")
        return {"tree_equal": tree, "e125_equal": e125, "quarter": 0.5 * (tree + e125)}

    inputs = quarter("val", n)
    inputs["previous_pair"] = np.load(OUT / "global-tree-e125-equal-val.npy")
    by = {}
    for arm, p in inputs.items():
        score, sig = scores.official_report(
            labels,
            p,
            val,
            g,
            {"all": masks["all"], "late": masks["late"], "early_disjoint": clean},
        )
        by[arm] = ndcg_per_feed(p, labels["target"].to_numpy(), n.cumsum() - n, n)
        np.testing.assert_allclose(
            [score["all"], score["late"]],
            [by[arm].mean(), by[arm][masks["late"]].mean()],
            rtol=0,
            atol=2e-10,
        )
        rep["metrics"][arm] = score
        rep["organizer"] = sig
    old = json.loads((nn / "results.json").read_text())["metrics"]["equal"]
    np.testing.assert_allclose(
        [rep["metrics"]["e125_equal"][k] for k in ("all", "late")],
        [old[k] for k in ("all", "late")],
        rtol=0,
        atol=2e-10,
    )
    for arm in ("e125_equal", "tree_equal", "previous_pair"):
        rep["paired"]["quarter_minus_" + arm] = {
            k: blend.pair(
                by["quarter"][masks[k]],
                by[arm][masks[k]],
                uid[masks[k]],
                feed[masks[k]],
            )
            for k in ("all", "late")
        }
    full = quarter("test", tn)["quarter"]
    rep["submission"] = blend.serialize_submission(
        OUT / "global-four-quarter-submission.parquet", full, keys, blend.TEMPLATE
    )
    write_array(OUT / "global-four-quarter-val.npy", inputs["quarter"])
    write_array(OUT / "global-four-quarter-test.npy", full)
    for p in (OUT / "quarter.json", Path(__file__).with_name("quarter.json")):
        json_out(p, rep)
    print(rep["metrics"], rep["submission"], flush=True)


if __name__ == "__main__":
    main()
