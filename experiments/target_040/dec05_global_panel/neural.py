"""Predeclared half tree and half E125 blend inside one independent global source roster."""

import json
from pathlib import Path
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
    source = json.loads((OUT / "panel.json").read_text())
    tr = json.loads((OUT / "nested.json").read_text())
    nn = OUT.parent / "dec05_global_e125"
    nr = json.loads((nn / "results.json").read_text())
    net = max(ARMS, key=lambda arm: nr["metrics"][arm]["early_disjoint"])
    tree = tr["chosen"]
    for arm in ARMS:
        assert (
            nr["training"][arm]["protocol"]["source_fidx_sha256"][arm]
            == source["arms"][arm]["fidx_sha256"]
        )
    val, g, lab, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy().astype("i8")
    tn = test["M"].to_numpy().astype("i8")
    uid, feed = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    re = dict(
        tree=tree,
        neural=net,
        shares=[0.5, 0.5],
        source_supervised_plus_policy=source["distinct_supervised_plus_policy"],
        metrics={},
        paired={},
        selection="Compare early-selected uniform/adapted arm of each modality, then fix equal within-feed z-score weight.",
    )
    t = np.load(OUT / f"{tree}-val.npy")
    e = np.load(nn / net / "val.npy")
    v = 0.5 * normalize(t, n) + 0.5 * normalize(e, n)
    per = {}
    for model, z in (("tree", t), ("neural", e), ("equal", v)):
        score, sig = scores.official_report(
            lab,
            z,
            val,
            g,
            {"all": masks["all"], "late": masks["late"], "early_disjoint": clean},
        )
        per[model] = ndcg_per_feed(z, lab["target"].to_numpy(), n.cumsum() - n, n)
        np.testing.assert_allclose(
            [score["all"], score["late"]],
            [per[model].mean(), per[model][masks["late"]].mean()],
            rtol=0,
            atol=2e-10,
        )
        re["metrics"][model] = score
        re["organizer"] = sig
    for arm in ("tree", "neural"):
        re["paired"]["equal_minus_" + arm] = {
            k: blend.pair(
                per["equal"][masks[k]],
                per[arm][masks[k]],
                uid[masks[k]],
                feed[masks[k]],
            )
            for k in ("all", "late")
        }
    full = 0.5 * normalize(np.load(OUT / f"{tree}-test.npy"), tn) + 0.5 * normalize(
        np.load(nn / net / "test.npy"), tn
    )
    re["submission"] = blend.serialize_submission(
        OUT / "global-tree-e125-equal-submission.parquet", full, keys, blend.TEMPLATE
    )
    write_array(OUT / "global-tree-e125-equal-val.npy", v)
    write_array(OUT / "global-tree-e125-equal-test.npy", full)
    for p in (OUT / "neural.json", Path(__file__).with_name("neural.json")):
        json_out(p, re)
    print(re["metrics"], re["submission"], flush=True)


if __name__ == "__main__":
    main()
