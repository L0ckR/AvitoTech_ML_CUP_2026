"""Compare the three history treatments and their fixed .125 ensemble transfer using organizer code."""

import json
from pathlib import Path
import numpy as np
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR, SOURCE
from ..dec05_teacher_gate.trees import OUT as TREE
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .features import OUT, MODES


def ordering_effect(table, g, labels, masks, real, sham):
    """Swap category slot schedules independently of item order inside each category."""
    from avito_ranker.data.flatten import read_flat

    n = table["M"].to_numpy()
    c = read_flat("val", "cand_category_id")
    item = read_flat("val", "cand_item_id")
    offsets = n.cumsum() - n
    pos = np.arange(len(item)) - offsets[g]
    orders = {
        k: np.lexsort((item, -v, g)) for k, v in (("true", real), ("shuffled", sham))
    }
    per = {}
    for schedule in orders:
        slots = orders[schedule]
        # Sort the destination slots by (feed, category, slot), preserving the category schedule.
        destinations = np.lexsort((pos, c[slots], g))
        for inner, ordr in orders.items():
            src = ordr[np.lexsort((pos, c[ordr], g))]
            np.testing.assert_array_equal(c[src], c[slots[destinations]])
            hybrid = np.empty(len(item), "f4")
            hybrid[src] = -pos[destinations]
            per[schedule + "_" + inner] = score(n, labels["target"].to_numpy(), hybrid)
    user = table["user_id"].to_numpy()
    feed = table["feed_id"].to_numpy()
    out = {}
    for name in ("all", "late"):
        ix = masks[name]
        ref = per["shuffled_shuffled"][ix]
        out[name] = {
            k: dict(
                ndcg=float(x[ix].mean()),
                versus_shuffled=blend.pair(x[ix], ref, user[ix], feed[ix]),
            )
            for k, x in per.items()
        }
    return out


def run():
    if (OUT / "results.json").exists():
        return
    v, g, labels, t, keys, masks, clean = split_data()
    ground = labels["target"].to_numpy()
    bu = v["user_id"].to_numpy()
    fe = v["feed_id"].to_numpy()
    ref = json.loads((TREE / "results.json").read_text())
    rep = dict(
        fixed_share=0.125,
        training=json.loads((OUT / "training.json").read_text()),
        features=json.loads((OUT / "features.json").read_text()),
        standalone={},
        fixed={},
        paired={},
        submissions={},
    )
    for s, n in (("val", v["M"].to_numpy()), ("test", t["M"].to_numpy())):
        raw = {k: np.load(OUT / f"{k}-{s}.npy") for k in ("baseline", *MODES)}
        if s == "val":
            rep["category_schedule_then_item_order"] = ordering_effect(
                v, g, labels, masks, raw["true"], raw["shuffled"]
            )
        base = zscore(np.load(OUT / f"native-{s}.npy"), n)
        student = zscore(zscore(np.load(SOURCE / f"early-{s}.npy"), n), n)
        for stage in ("oof", "temporal") if s == "val" else ("test",):
            anchor = (
                0.875 * zscore(np.load(ANCHOR / f"{stage}.npy"), n) + 0.125 * student
            )
            pool = {
                k: anchor + 0.125 * (zscore(val, n) - base) for k, val in raw.items()
            }
            write_array(OUT / f"fixed-true-{stage}.npy", pool["true"])
            if stage == "test":
                for key, val in (("standalone", raw["true"]), ("fixed", pool["true"])):
                    rep["submissions"][key] = blend.serialize_submission(
                        OUT / f"personal-successors-{key}.parquet",
                        val,
                        keys,
                        blend.TEMPLATE,
                    )
                checked = OUT / "check-baseline.parquet"
                rep["baseline_sha256"] = blend.serialize_submission(
                    checked, pool["baseline"], keys, blend.TEMPLATE
                )["sha256"]
                assert rep["baseline_sha256"] == ref["submission"]["sha256"]
                checked.unlink()
                continue
            wave = masks["all" if stage == "oof" else "late"]
            scopes = (
                {"wave": wave, "clean_early": clean}
                if stage == "oof"
                else {"wave": wave}
            )
            by_feed = {}
            for arm, values in (("standalone", raw), ("fixed", pool)):
                local = by_feed[arm] = {}
                for key, val in values.items():
                    off, sig = scores.official_report(labels, val, v, g, scopes)
                    per = score(n, ground, val)
                    for name, ids in scopes.items():
                        np.testing.assert_allclose(
                            off[name], per[ids].mean(), atol=2e-10, rtol=0
                        )
                    local[key] = per[wave]
                    rep[arm].setdefault(stage, {})[key] = off
                    rep["organizer"] = sig
            np.testing.assert_allclose(
                [
                    rep["standalone"][stage]["baseline"]["wave"],
                    rep["fixed"][stage]["baseline"]["wave"],
                ],
                [ref[stage]["residual"], ref[stage]["fixed"]],
                atol=2e-10,
                rtol=0,
            )
            rep["paired"][stage] = {}
            for first, second in [
                ("true", "baseline"),
                ("true", "marginals"),
                ("true", "shuffled"),
                ("marginals", "baseline"),
            ]:
                rep["paired"][stage][first + "_minus_" + second] = {
                    arm: blend.pair(d[first], d[second], bu[wave], fe[wave])
                    for arm, d in by_feed.items()
                }
    for path in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(path, rep)
    print(rep["standalone"], rep["fixed"], rep["submissions"], flush=True)


if __name__ == "__main__":
    run()
