"""Measure forward and buyer-held-out changes from E125 fine-tuning with both trees fixed."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_e125.compare_96k import HISTORY64
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .fit import ARMS, COMPARISON, OUT


def read_predictions(folder, split, sizes):
    receipt = json.loads((folder / f"{split}.json").read_bytes())
    result = {}
    for variant in ("raw", "ft"):
        arms = []
        for a in ARMS:
            path = folder / f"{a}-{variant}-{split}.npy"
            if ridge.digest(path) != receipt[a]["predictions_sha256"][variant]:
                raise ValueError(f"{path} hash differs")
            x = np.load(path)
            if x.shape != (sizes.sum(),) or not np.isfinite(x).all():
                raise ValueError(f"{path} has invalid candidate scores")
            arms.append(ridge.zscore(x, sizes))
        result[variant] = 0.5 * (arms[0] + arms[1])
    return result


def trees(tag, sizes, receipt):
    arms = []
    for a in ARMS:
        path = HISTORY64 / f"{a}-65536/{tag}.npy"
        if ridge.digest(path) != receipt["fixed_64k_tree_input_sha256"][tag][a]:
            raise ValueError("The fixed history tree changed")
        arms.append(normalize(np.load(path), sizes))
    return 0.5 * (arms[0] + arms[1])


def main(forward_only):
    protocol = json.loads((OUT / "protocol.json").read_bytes())
    previous = json.loads((COMPARISON / "results.json").read_bytes())
    val, g, labels, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy()
    nt = test["M"].to_numpy()
    uid = val["user_id"].to_numpy()
    fid = val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    tree = trees("val", n, previous)
    report = {
        "training_protocol": protocol,
        "organizer": previous["organizer"],
        "metrics": {},
        "paired": {},
        "control_source": previous["metrics"]["98304_early"]["history64_quarter"],
    }
    for panel in ("forward",) if forward_only else ("forward", "oof"):
        waves = {"early_disjoint": clean, "late": masks["late"]}
        names = ["forward"]
        if panel == "oof":
            waves["all"] = masks["all"]
            names = [f"fold{k}" for k in range(5)]
        output = {v: np.full(len(y), np.nan, "f4") for v in ("raw", "ft")}
        for name in names:
            folder = OUT / name
            ids = np.load(folder / "held-fidx.npy")
            if digest(ids) != protocol["phases"][name]["held_sha256"]:
                raise ValueError("Held IDs changed")
            keep = np.isin(np.arange(len(n)), ids)
            row = keep[g]
            packed = read_predictions(folder, "val", n[keep])
            for v, arr in packed.items():
                if np.isfinite(output[v][row]).any():
                    raise ValueError("Overlapping folds")
                output[v][row] = arr
        parts = {}
        for v, net in output.items():
            for wave, m in waves.items():
                if not np.isfinite(net[m[g]]).all():
                    raise ValueError(f"Missing held predictions for {wave}")
            # Outside the forward evaluation waves no labels were scored. Zero padding
            # simply supplies a finite array to the scorer, which filters by feed.
            finite = np.nan_to_num(net)
            for family, logits in (
                ("neural", finite),
                ("quarter", 0.5 * (finite + tree)),
            ):
                stem = f"{panel}-{family}-{v}"
                official, signature = scores.official_report(
                    labels, logits, val, g, waves
                )
                if signature != report["organizer"]:
                    raise ValueError("Different organizer scorer")
                parts[stem] = ridge.score(n, y, logits)
                for key, m in waves.items():
                    np.testing.assert_allclose(
                        official[key], parts[stem][m].mean(), atol=2e-10, rtol=0
                    )
                report["metrics"][stem] = official
                if panel == "oof":
                    write_array(OUT / f"{stem}.npy", logits)
        for family in ("neural", "quarter"):
            stem = f"{panel}-{family}"
            report["paired"][stem] = {
                key: blend.pair(
                    parts[stem + "-ft"][m], parts[stem + "-raw"][m], uid[m], fid[m]
                )
                for key, m in waves.items()
            }
        print(
            "MEASURED",
            panel,
            report["metrics"][f"{panel}-quarter-raw"],
            report["metrics"][f"{panel}-quarter-ft"],
            flush=True,
        )
    names = (
        ["forward"] if forward_only else ["forward", *(f"fold{k}" for k in range(5))]
    )
    report["execution"] = {
        name: {
            task: json.loads((OUT / name / f"{task}.json").read_bytes())
            for task in (
                ("train", "val", "test") if name == "forward" else ("train", "val")
            )
        }
        for name in names
    }
    choice = max(
        ("raw", "ft"),
        key=lambda name: report["metrics"][f"forward-quarter-{name}"]["early_disjoint"],
    )
    report["early_selected"] = choice
    if forward_only:
        fp = read_predictions(OUT / "forward", "test", nt)
        z = trees("test", nt, previous)
        report["submissions"] = {}
        for kind, pred in fp.items():
            q = 0.5 * (z + pred)
            write_array(OUT / f"quarter-{kind}-test.npy", q)
            report["submissions"][kind] = blend.serialize_submission(
                OUT / f"quarter-{kind}-submission.parquet", q, keys, blend.TEMPLATE
            )
    else:
        forward = json.loads((OUT / "forward-results.json").read_text())
        if choice != forward["early_selected"]:
            raise ValueError("Early decision changed")
        report["submissions"] = forward["submissions"]
        for sub in report["submissions"].values():
            if ridge.digest(Path(sub["file"])) != sub["sha256"]:
                raise ValueError("Published submission changed")
    filename = "forward-results.json" if forward_only else "results.json"
    json_out(OUT / filename, report)
    json_out(Path(__file__).with_name(filename), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--forward", action="store_true")
    main(p.parse_args().forward)
