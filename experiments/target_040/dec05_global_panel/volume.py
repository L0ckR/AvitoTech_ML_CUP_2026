"""Measure the 8k/16k comparison with a nested half that balances odd-count length/time cells."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from .panel import ARMS, OUT, make
from .train import run


def main():
    before = json.loads((OUT / "panel.json").read_text())
    make()
    after = json.loads((OUT / "panel.json").read_text())
    for arm in ARMS:
        assert before["arms"][arm] == after["arms"][arm]
        assert before["arms"][arm + "-8k"] == after["arms"][arm + "-8k"]
    assert before["offset_fidx_sha256"] == after["offset_fidx_sha256"]
    run(("-8k-balanced",), ("val",))
    val, g, labels, _, _, masks, clean = split_data()
    n = val["M"].to_numpy().astype("i8")
    uid = val["user_id"].to_numpy()
    feed = val["feed_id"].to_numpy()
    rep = dict(
        models={},
        paired={},
        selection="16k remains unchanged. The supplementary nested half alternates the rounding of odd-valued quotas across sorted size/time strata instead of placing rounding ties into shorter-length strata.",
    )
    per = {}
    for arm in ARMS:
        for tag in ("", "-8k-balanced"):
            key = arm + tag
            v = np.load(OUT / f"{key}-val.npy")
            score, sig = scores.official_report(
                labels,
                v,
                val,
                g,
                {"all": masks["all"], "late": masks["late"], "early_disjoint": clean},
            )
            per[key] = ndcg_per_feed(v, labels["target"].to_numpy(), n.cumsum() - n, n)
            np.testing.assert_allclose(
                [score["all"], score["late"]],
                [per[key].mean(), per[key][masks["late"]].mean()],
                rtol=0,
                atol=2e-10,
            )
            rep["models"][key] = score
            rep["organizer"] = sig
    for lhs, rhs in (
        ("adapted", "adapted-8k-balanced"),
        ("uniform", "uniform-8k-balanced"),
        ("adapted-8k-balanced", "uniform-8k-balanced"),
    ):
        rep["paired"][lhs + "_minus_" + rhs] = {
            k: blend.pair(
                per[lhs][masks[k]], per[rhs][masks[k]], uid[masks[k]], feed[masks[k]]
            )
            for k in ("all", "late")
        }
    for path in (OUT / "volume.json", Path(__file__).with_name("volume.json")):
        json_out(path, rep)
    print(rep["models"], rep["paired"], flush=True)


if __name__ == "__main__":
    main()
