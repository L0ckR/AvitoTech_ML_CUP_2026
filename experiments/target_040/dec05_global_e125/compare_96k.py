"""Compare the same neural, tree and history-tree mixtures at 64k/96k after early checkpoint selection."""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .mixed_scale import HISTORY, TREES, source_budget
from .scaled_train import release
from .train import ARMS, NATIVE, ROOT, predict, select_device

SIZES = (65536, 98304)
FAMILIES = ("neural", "plain_quarter", "history_quarter", "history64_quarter")
OUT = ROOT / "scaled-98304-e4/scaling-comparison"
HISTORY64 = NATIVE.parent / "dec05_global_scaled_history"


def prepare(folder, epoch, dev):
    if epoch == 4:
        return
    for split in ("val", "test"):
        try:
            predict(split, dev, epoch, folder)
        except torch.cuda.OutOfMemoryError:
            pass
        if any(not (folder / a / f"epoch{epoch}-{split}.npy").exists() for a in ARMS):
            release()
            predict(split, torch.device("cpu"), epoch, folder)
        release()


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(exist_ok=True, parents=True)
    val, group, labels, test, keys, masks, clean = split_data()
    masks = {**masks, "early_disjoint": clean}
    sizes = val["M"].to_numpy()
    nt = test["M"].to_numpy()
    users = val["user_id"].to_numpy()
    feeds = val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    trees = {}
    tree64_meta = json.loads((HISTORY64 / "panel.json").read_text())
    report = {
        "scope": "Matched nested neural panels from one global manifest. A fixed pair of trees has either 16k or 64k per arm. The same tree predictions enter both scales and each model has a quarter share. The early checkpoint maximizes equal two-network NDCG on 2052 independent earlier feeds, common epoch for both strategies. No late labels in selection. Fixed fourth is separate.",
        "sources": {},
        "checkpoint": {},
        "metrics": {},
        "paired_vs_64k": {},
        "submissions": {},
    }
    for tag, n in (("val", sizes), ("test", nt)):
        files = [HISTORY64 / f"{a}-65536/{tag}.npy" for a in ARMS]
        report.setdefault("fixed_64k_tree_input_sha256", {})[tag] = {
            a: ridge.digest(p) for a, p in zip(ARMS, files, strict=True)
        }
        trees[tag] = {
            "plain_quarter": 0.5
            * sum(normalize(np.load(TREES / f"{a}-{tag}.npy"), n) for a in ARMS),
            "history_quarter": 0.5
            * sum(normalize(np.load(HISTORY / a / f"true-{tag}.npy"), n) for a in ARMS),
            "history64_quarter": 0.5 * sum(normalize(np.load(p), n) for p in files),
        }
    by = {}
    results = {}
    device, headroom = select_device()
    if (
        device.type == "cpu"
        and torch.cuda.is_available()
        and not os.getenv("GLOBAL_E125_CPU")
    ):
        for _ in range(6):
            time.sleep(10)
            device, headroom = select_device()
            if device.type == "cuda":
                break
    print(
        "Early-checkpoint inference device",
        device,
        "initial free",
        headroom,
        flush=True,
    )
    for size in SIZES:
        folder = ROOT / f"scaled-{size}-e4"
        selected = json.loads((folder / "early-curve.json").read_text())
        which = int(max(selected, key=lambda ep: selected[ep]["equal"]))
        report["checkpoint"][size] = {
            "fixed": 4,
            "selected": which,
            "early_curve": selected,
        }
        print(
            "Selected early checkpoint",
            size,
            which,
            selected[str(which)]["equal"],
            flush=True,
        )
        report["sources"][size] = {
            "plain": source_budget(size=size),
            "history": source_budget(size=size, history=True),
            "history64": source_budget(size=size, history=True, history_dir=HISTORY64),
        }
        data_scope = report["sources"][size]["history64"]
        hashes = data_scope["source_fidx_sha256"]
        for a in ARMS:
            ids = np.load(ROOT / f"scaling/{a}-65536-fidx.npy")
            bigger = np.load(ROOT / f"scaling/{a}-{size}-fidx.npy")
            if (
                digest(ids.astype("<i8")) != tree64_meta["arm_sha256"][a]
                or not np.isin(ids, bigger).all()
            ):
                raise ValueError(f"{a} 64k tree rows are outside {size} E125 draws")
            hashes[f"tree_{a}"] = tree64_meta["arm_sha256"][a]
        data_scope.pop("pair_uses")
        if size == 65536 and (
            data_scope["union_with_policy_fit"] != tree64_meta["active_union"]
            or data_scope["union_with_policy_sha256"] != tree64_meta["active_sha256"]
        ):
            raise ValueError("64k history tree source union differs")
        prepare(folder, which, device)
        for rule, epoch in (("fixed", 4), ("early", which)):
            metrics = {}
            for tag, n in (("val", sizes), ("test", nt)):
                fn = f"{tag}.npy" if epoch == 4 else f"epoch{epoch}-{tag}.npy"
                raw = {a: np.load(folder / a / fn) for a in ARMS}
                eq = 0.5 * sum(ridge.zscore(p, n) for p in raw.values())
                parts = {
                    "neural": eq,
                    **{k: 0.5 * (eq + t) for k, t in trees[tag].items()},
                }
                if tag == "val":
                    if rule == "early":
                        for arm, values in raw.items():
                            metrics[arm], _ = scores.official_report(
                                labels, values, val, group, masks
                            )
                    for name, logits in parts.items():
                        metrics[name], signature = scores.official_report(
                            labels, logits, val, group, masks
                        )
                        per = ridge.score(n, y, logits)
                        for k, m in masks.items():
                            np.testing.assert_allclose(
                                per[m].mean(), metrics[name][k], atol=2e-10, rtol=0
                            )
                        by[size, rule, name] = per
                    report["organizer"] = signature
                elif size == 98304:
                    for name, logits in parts.items():
                        results[rule, name] = logits
            report["metrics"][f"{size}_{rule}"] = metrics
    for rule in ("fixed", "early"):
        for name in FAMILIES:
            big = by[98304, rule, name]
            small = by[65536, rule, name]
            report["paired_vs_64k"][f"{rule}_{name}"] = {
                k: blend.pair(big[m], small[m], users[m], feeds[m])
                for k, m in masks.items()
            }
    # Check the prior release inside the exact same scorer and all key ordering.
    for name, p in (
        ("neural", ROOT / "scaled-65536-e4/results.json"),
        ("plain_quarter", ROOT / "scaled-65536-e4/with-global-trees/results.json"),
        ("history_quarter", ROOT / "scaled-65536-e4/with-history-trees/results.json"),
    ):
        old = json.loads(p.read_text())["metrics"][
            "equal" if name == "neural" else "quarter"
        ]
        for k, m in old.items():
            np.testing.assert_allclose(
                report["metrics"]["65536_fixed"][name][k], m, atol=2e-10, rtol=0
            )
    old_history64 = json.loads((HISTORY64 / "results.json").read_text())["metrics"][
        "quarter_65536"
    ]
    for k, m in old_history64.items():
        np.testing.assert_allclose(
            report["metrics"]["65536_fixed"]["history64_quarter"][k],
            m,
            atol=2e-10,
            rtol=0,
        )
    selected = max(
        results,
        key=lambda key: report["metrics"]["98304_" + key[0]][key[1]]["early_disjoint"],
    )
    report["best_on_clean_early"] = list(selected)
    for rule, name in sorted(
        {
            ("early", "neural"),
            ("fixed", "history_quarter"),
            ("fixed", "history64_quarter"),
            ("early", "history64_quarter"),
            selected,
        }
    ):
        basename = f"{rule}-{name}"
        pred = results[rule, name]
        write_array(OUT / f"{basename}-test.npy", pred)
        report["submissions"][basename] = blend.serialize_submission(
            OUT / f"{basename}-submission.parquet", pred, keys, blend.TEMPLATE
        )
    json_out(OUT / "results.json", report)
    json_out(Path(__file__).with_name("scaled-98304-comparison.json"), report)
    print(report["checkpoint"], report["metrics"], report["submissions"], flush=True)


if __name__ == "__main__":
    main()
