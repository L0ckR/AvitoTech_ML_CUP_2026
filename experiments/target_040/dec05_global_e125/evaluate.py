"""Verify the official metric for the two global-panel E125 models and their frozen mean."""

import json
from pathlib import Path

import numpy as np

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .train import ARMS, EPOCHS, OUT, ROOT


def main():
    val, group, labels, test, keys, masks, clean = split_data()
    sizes = val["M"].to_numpy()
    test_sizes = test["M"].to_numpy()
    users, feeds = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    masks = {**masks, "early_disjoint": clean}
    fit = {arm: json.loads((OUT / arm / "fit.json").read_text()) for arm in ARMS}
    protocol = json.loads((OUT / "protocol.json").read_text())
    if protocol["policy_fit_plus_union"] * 5 >= protocol["total_train"] or any(
        x["protocol"] != protocol for x in fit.values()
    ):
        raise ValueError("Both arms must share a verified limited source panel")
    val_pred = {arm: np.load(OUT / arm / "val.npy") for arm in ARMS}
    test_pred = {arm: np.load(OUT / arm / "test.npy") for arm in ARMS}
    for data, shape, tag in ((val_pred, sizes, "val"), (test_pred, test_sizes, "test")):
        uniform, adapted = (ridge.zscore(data[k], shape) for k in ARMS)
        data["equal"] = 0.5 * (uniform + adapted)
        write_array(OUT / f"equal-{tag}.npy", data["equal"])
    per = {}
    report = {
        "training": fit,
        "metrics": {},
        "paired": {},
        "scope": "Two E125 networks trained from random initialization on matched subsets of the same global manifest; click-free policy scores all source impression metadata. No other train donors or pretrained weights, and no val labels in training, epoch choice or fixed mean.",
        "mean": "Fixed equal mean after standardization within each feed",
    }
    for arm, pred in val_pred.items():
        measured, signature = scores.official_report(labels, pred, val, group, masks)
        per[arm] = ridge.score(sizes, y, pred)
        for split, mask in masks.items():
            np.testing.assert_allclose(
                measured[split], per[arm][mask].mean(), rtol=0, atol=2e-10
            )
        report["metrics"][arm] = measured
        report["organizer"] = signature
        print(arm, measured, flush=True)
    for a, b in (("adapted", "uniform"), ("equal", "uniform"), ("equal", "adapted")):
        report["paired"][f"{a}_minus_{b}"] = {
            k: blend.pair(per[a][m], per[b][m], users[m], feeds[m])
            for k, m in masks.items()
        }
    chosen = max(
        report["metrics"], key=lambda a: report["metrics"][a]["early_disjoint"]
    )
    report["best_on_clean_early"] = chosen
    for arm in sorted({"equal", chosen}):
        report.setdefault("submissions", {})[arm] = blend.serialize_submission(
            OUT / f"{arm}-submission.parquet", test_pred[arm], keys, blend.TEMPLATE
        )
    report["test_adapted_vs_uniform"] = blend.test_changes(
        test_pred["adapted"],
        test_pred["uniform"],
        np.repeat(np.arange(len(test_sizes)), test_sizes),
        test_sizes,
        keys[:, 1],
    )
    if OUT != ROOT:
        report["early_curve"] = json.loads((OUT / "early-curve.json").read_text())
        report["vs_nested_16k"] = {}
        first_epoch = {}
        for arm in (*ARMS, "equal"):
            parent = (
                ROOT / f"{arm}-val.npy" if arm == "equal" else ROOT / arm / "val.npy"
            )
            baseline = ridge.score(sizes, y, np.load(parent))
            report["vs_nested_16k"][arm] = {
                k: blend.pair(per[arm][m], baseline[m], users[m], feeds[m])
                for k, m in masks.items()
            }
            if EPOCHS > 1:
                if arm in ARMS:
                    first_epoch[arm] = np.load(OUT / arm / "epoch1-val.npy")
                else:
                    first_epoch[arm] = 0.5 * (
                        ridge.zscore(first_epoch["uniform"], sizes)
                        + ridge.zscore(first_epoch["adapted"], sizes)
                    )
                early_model = first_epoch[arm]
                metric, _ = scores.official_report(
                    labels, early_model, val, group, masks
                )
                early_parts = ridge.score(sizes, y, early_model)
                for k, mask in masks.items():
                    np.testing.assert_allclose(
                        metric[k], early_parts[mask].mean(), rtol=0, atol=2e-10
                    )
                report.setdefault("epoch_one_vs_16k_four_epochs", {})[arm] = {
                    "metrics": metric,
                    "paired": {
                        k: blend.pair(early_parts[m], baseline[m], users[m], feeds[m])
                        for k, m in masks.items()
                    },
                }
        if EPOCHS > 1:
            step_count = protocol["arm_train_feeds"] // protocol["optimizer_batch"]
            report["epoch_one_note"] = (
                f"The first epoch has {step_count} updates, the 16k comparator has 1024. "
                f"The scaled model follows a {step_count * EPOCHS}-step schedule, so its learning rate has not yet decayed to zero."
            )
    json_out(OUT / "results.json", report)
    if OUT == ROOT:
        json_out(Path(__file__).with_name("results.json"), report)
    else:
        json_out(Path(__file__).with_name(OUT.name + ".json"), report)
    print("Selected", chosen, report["submissions"], flush=True)


if __name__ == "__main__":
    main()
