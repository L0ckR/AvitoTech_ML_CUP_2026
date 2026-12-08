"""Transfer learned tower changes to the incumbent with earlier OOF calibration only."""

import json
import numpy as np
from ..all_shards_boost.evaluate import blend, measure, raw_inputs
from ..choice_expert.evaluate import FIT_END, TUNE_END
from ..full_list_sampling.evaluate import pairwise
from .stage import WORK, HERE

ARMS = ["native", "real", "sham"]


def main():
    raw, fit, base, _ = raw_inputs()
    f, i, y, t = [
        raw[k].to_numpy() for k in ("feed_id", "item_id", "target", "timestamp")
    ]
    folder = WORK / "val"
    np.testing.assert_array_equal(
        np.repeat(np.load(folder / "feed.npy"), np.load(folder / "size.npy")), f
    )
    np.testing.assert_array_equal(np.load(folder / "item.npy"), i)
    np.testing.assert_array_equal(np.load(folder / "target.npy"), y)
    logits = {a: np.load(WORK / (a + "-val.npy")) for a in ARMS}
    assert all(np.isfinite(v).all() and v.shape == base.shape for v in logits.values())
    scores = {}
    cal = {}
    for arm, s in logits.items():
        scores[arm + "_standalone"] = s
        scores[arm], cal[arm] = blend(base, s, y, f, fit)
    for arm in ["real", "sham"]:
        scores[arm + "_change"], cal[arm + "_change"] = blend(
            base, logits[arm] - logits["native"], y, f, fit
        )
    levels = measure(raw, base, scores)
    scores["base"] = base
    comparisons = [
        ("real_change", "base"),
        ("sham_change", "base"),
        ("real_change", "sham_change"),
        ("real", "base"),
        ("real", "native"),
        ("real", "sham"),
        ("real_standalone", "native_standalone"),
        ("real_standalone", "sham_standalone"),
    ]
    waves = {}
    for name, mask in [
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        record = {}
        for a, b in comparisons:
            rec = pairwise(scores[a][mask], scores[b][mask], f[mask], i[mask], y[mask])
            measured = lambda k: (
                levels[name]["base"]
                if k == "base"
                else levels[name]["scores"][k]["ndcg"]
            )
            np.testing.assert_allclose(
                rec["full_ndcg_delta"], measured(a) - measured(b), atol=1e-12, rtol=0.0
            )
            record[a + "_vs_" + b] = rec
        waves[name] = record
    gate = all(
        waves[w][k]["full_ndcg_delta"] > limit
        for w in waves
        for k, limit in [
            ("real_change_vs_base", 0.0005),
            ("real_change_vs_sham_change", 0),
        ]
    )
    (HERE / "evaluation.json").write_text(
        json.dumps(
            dict(heldout=levels, comparison=waves, coefficients=cal, gate=gate),
            indent=2,
        )
        + "\n"
    )
    print(
        {
            w: {k: round(v["full_ndcg_delta"], 7) for k, v in row.items()}
            for w, row in waves.items()
        }
    )


if __name__ == "__main__":
    main()
