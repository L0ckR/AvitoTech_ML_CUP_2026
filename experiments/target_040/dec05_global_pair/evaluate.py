"""Audit unchanged optimizer examples and measure the preregistered 50/50 architecture pair."""

import json
from pathlib import Path

import numpy as np

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_e125.train import OUT as GLOBAL
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .train import OUT, ROOT, SHA, TOTAL_STEPS


def main():
    val, g, lab, test, keys, masks, early = split_data()
    n = val["M"].to_numpy()
    nt = test["M"].to_numpy()
    u, f = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    y = lab["target"].to_numpy()
    mask = {**masks, "early_disjoint": early}
    fit = json.loads((OUT / "fit.json").read_text())
    base = json.loads((GLOBAL / "adapted/fit.json").read_text())
    assert (
        fit["protocol"]["pair_archive"] == SHA
        and fit["steps"] == base["steps"] == TOTAL_STEPS
    )
    assert fit["protocol"]["matched"] == base["protocol"]
    assert (
        fit["protocol"]["source_sha256"]
        == base["protocol"]["source_fidx_sha256"]["adapted"]
    )
    record = {
        "fit": fit,
        "metrics": {},
        "paired": {},
        "submissions": {},
        "prediction_receipts": {},
    }
    for split, m in (("val", n), ("test", nt)):
        meta = json.loads((OUT / f"{split}-receipt.json").read_text())
        model = np.load(OUT / f"{split}.npy")
        assert digest(model) == meta["sha256"] and meta["rows"] == len(model) == m.sum()
        assert meta["max_original_M"] == int(m.max()) and np.isfinite(model).all()
        record["prediction_receipts"][split] = meta
        ctrl = np.load(GLOBAL / "adapted" / f"{split}.npy")
        predictions = {
            "E125": ctrl,
            "pair": model,
            "half": 0.5 * (ridge.zscore(ctrl, m) + ridge.zscore(model, m)),
        }
        pairs = [("pair", "E125"), ("half", "E125"), ("half", "pair")]
        publish = ["pair", "half"]
        if OUT != ROOT:
            global_equal = ridge.zscore(np.load(GLOBAL / f"equal-{split}.npy"), m)
            predictions["equal_E125"] = global_equal
            predictions["equal_with_pair16"] = (
                0.75 * global_equal
                + 0.25 * ridge.zscore(np.load(ROOT / f"{split}.npy"), m)
            )
            predictions["equal_with_pair64"] = (
                0.75 * global_equal + 0.25 * ridge.zscore(model, m)
            )
            pairs += [
                ("equal_with_pair64", "equal_E125"),
                ("equal_with_pair64", "equal_with_pair16"),
            ]
            publish.append("equal_with_pair64")
            write_array(
                OUT / f"equal_with_pair64-{split}.npy", predictions["equal_with_pair64"]
            )
        write_array(OUT / f"half-{split}.npy", predictions["half"])
        if split == "val":
            per = {}
            for arm, sc in predictions.items():
                record["metrics"][arm], sig = scores.official_report(
                    lab, sc, val, g, mask
                )
                per[arm] = ridge.score(n, y, sc)
                for k, selected in mask.items():
                    np.testing.assert_allclose(
                        record["metrics"][arm][k],
                        per[arm][selected].mean(),
                        atol=2e-10,
                        rtol=0.0,
                    )
            record["organizer"] = sig
            for a, b in pairs:
                record["paired"][f"{a}_vs_{b}"] = {
                    k: blend.pair(
                        per[a][selected], per[b][selected], u[selected], f[selected]
                    )
                    for k, selected in mask.items()
                }
        else:
            for a in publish:
                record["submissions"][a] = blend.serialize_submission(
                    OUT / f"submission-{a}.parquet",
                    predictions[a],
                    keys,
                    blend.TEMPLATE,
                )
            record["modified_test_rankings"] = blend.test_changes(
                predictions["half"],
                ctrl,
                np.repeat(np.arange(len(m)), m),
                m,
                keys[:, 1],
            )
    record["mixture"] = (
        f"Preregistered .5*z(PairRanker, depth 128) + .5*z(E125 adapted, depth 256). Both trained from scratch on the same {base['protocol']['arm_train_feeds']:,} adapted feeds. No val labels for fitting or for choosing an epoch or blend weight."
    )
    json_out(OUT / "results.json", record)
    name = (
        "results.json"
        if OUT == ROOT
        else f"results-{base['protocol']['arm_train_feeds']}.json"
    )
    json_out(Path(__file__).with_name(name), record)
    print(record["metrics"], record["submissions"], flush=True)


if __name__ == "__main__":
    main()
