"""Audit the two FDX draws and the full source union of the fixed global ensemble."""

import json
from pathlib import Path

import numpy as np
from avito_ranker.data.flatten import read_feeds

from ..dec04_native.panel import CELL
from ..dec04_native.panel import OUT as NATIVE
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_e125.compare_96k import HISTORY64
from ..dec05_global_e125.compare_96k import OUT as MIX
from ..dec05_global_e125.train import ARMS
from ..dec05_global_e125.train import ROOT as E125

OUT = NATIVE.parent / "dec05_global_native"
FDX = NATIVE / "global-panel"
PANEL_SHA = "f063b26f89febf3a68f39bfa29cecfac399e91f2595aa438288026bc21480a4c"
ARM_SHA = {
    "uniform": "b774fc23c8dd696f18a7cf75ac26e68c5c322f40b3650cb96c39996121036da3",
    "adapted": "c808444d943bd026267f4065a1336e0edc47eac20f0fc8c7f0c28da8e82dd849",
}


def audit():
    OUT.mkdir(exist_ok=True, parents=True)
    t = read_feeds("train")
    m = t["M"].to_numpy()
    u = t["user_id"].to_numpy()
    invalid = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    invalid = invalid[invalid > 0]
    prior = json.loads((MIX / "results.json").read_bytes())["sources"]["98304"][
        "history64"
    ]
    master = json.loads((NATIVE / "global-panel.json").read_bytes())
    with np.load(NATIVE / "global-panel.npz") as p:
        roster = p["roster"]
        pilot = roster[p["pilot"]]
        full = {arm: roster[p[arm]] for arm in ARMS}
        prob = {arm: p["prob"][p[arm]] for arm in ARMS}
    if (
        digest(roster) != PANEL_SHA
        or digest(roster) != master["roster_sha256"]
        or np.isin(u[roster], invalid).any()
    ):
        raise ValueError("Wrong bounded roster or overlapping known eval buyers")
    if len(pilot) != 32768 or digest(pilot) != master["pilot_sha256"]:
        raise ValueError("The click-free policy fit differs")
    inputs = {}
    for arm in ARMS:
        ids = full[arm]
        e125 = np.load(E125 / f"scaling/{arm}-98304-fidx.npy")
        tree = np.load(E125 / f"scaling/{arm}-65536-fidx.npy")
        if (
            len(np.unique(ids)) != 160000
            or not np.isin(e125, ids).all()
            or not np.isin(tree, e125).all()
        ):
            raise ValueError("The nested supervised arms differ")
        inputs[arm] = {
            "feeds": len(ids),
            "length_bins": np.bincount(
                np.digitize(m[ids], CELL), minlength=len(CELL) + 1
            ).tolist(),
            "source_fidx_sha256": digest(ids),
            "E125_sha256": digest(e125),
            "tree_sha256": digest(tree),
            "candidates": int(m[ids].sum()),
            "mean_p_random": float(prob[arm].mean()),
            "rows_p_ge_0.8": int((prob[arm] >= 0.8).sum()),
            "known_eval_buyers": 0,
        }
    if (
        any(inputs[a]["source_fidx_sha256"] != ARM_SHA[a] for a in ARMS)
        or inputs["uniform"]["length_bins"] != inputs["adapted"]["length_bins"]
    ):
        raise ValueError("Frozen cohort hashes or matched length strata differ")
    donor = np.load(HISTORY64 / "donors-fidx.npy")
    offset = np.load(NATIVE.parent / "dec05_global_panel/offset-calibration-fidx.npy")
    if (
        digest(donor) != prior["source_fidx_sha256"]["history_donors"]
        or digest(offset) != prior["offset_sha256"]
    ):
        raise ValueError("Tree feature-source SHA changed")
    old = np.unique(
        np.r_[
            donor,
            pilot,
            offset,
            *[np.load(E125 / f"scaling/{a}-98304-fidx.npy") for a in ARMS],
        ]
    )
    if digest(old) != prior["union_with_policy_sha256"]:
        raise ValueError("Existing global quarter budget changed")
    native = np.union1d(*full.values())
    labels = np.union1d(native, offset)
    union = np.unique(np.r_[old, native])
    if (
        len(roster) * 5 > len(t)
        or not np.isin(union, roster).all()
        or len(union) * 5 > len(t)
    ):
        raise ValueError("The blend exceeds the global budget")
    result = {
        "global_sha256": PANEL_SHA,
        "global_screened_metadata": len(t),
        "global_panel": len(roster),
        "pilot": len(pilot),
        "pilot_sha256": digest(pilot),
        "arms": inputs,
        "cross_arm_overlap": len(np.intersect1d(*full.values())),
        "fdx_supervised_union": len(native),
        "fdx_supervised_sha256": digest(native),
        "fdx_and_selection_union": len(np.union1d(native, pilot)),
        "tree_offsets": len(offset),
        "history_donors": len(donor),
        "previous_quarter_union": len(old),
        "supervised_and_tree_offsets": len(labels),
        "donors_also_in_supervised_or_offsets": len(np.intersect1d(donor, labels)),
        "ensemble_union": len(union),
        "ensemble_union_sha256": digest(union),
        "ensemble_fraction": len(union) / len(t),
        "protocol": "Two 20-ctx FDX rankers from scratch, identical initialization and optimizer seed 4519, width 192, five epochs, exam offset estimated separately within each draw. FDX = fixed mean of source weights after epochs 3, 4 and 5, followed by per-feed logit standardization. Ensemble fixed before any new FDX results: 25% of each FDX plus 50% of the existing frozen history64 + E125-96k fixed-epoch4 quarter. Raw and early source checkpoints are diagnostic only.",
    }
    json_out(OUT / "panel.json", result)
    json_out(Path(__file__).with_name("panel.json"), result)
    print("SOURCE AUDIT", result, flush=True)


if __name__ == "__main__":
    audit()
