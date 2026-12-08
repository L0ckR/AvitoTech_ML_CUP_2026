"""Verify the frozen source-dev winner and reproduce the student comparison at its original 1/8 share."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from avito_ranker.metrics import ndcg_per_feed

from ..dec04_ensemble.mixer import layout
from ..dec04_readout.ridge import zscore
from ..dec05_e125_packed.panel import json_out
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_ft.run import HOST
from ..dec05_native_lambdaloss.train import CHECKPOINT
from ..dec05_student_expand.checkpoint import (
    ANCHOR,
    DEST,
    FILES,
    SOURCE,
    STUDENT,
    TREE,
    matrix,
)
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import write_array

OUT = HOST / "dec05_native_epoch5"
E5 = "f1fed7a4982fd2a1e656972a083da1e3c6c00a9da1d97a2381e80607585e95df"


def snapshot():
    choice = json.loads((DEST / "selection.json").read_text())
    assert choice["selected"] == "source" and choice["slates_per_wave"] == 4096
    assert (
        choice["checkpoints"]["source"] == E5
        and choice["checkpoints"]["early"] == CHECKPOINT
    )
    assert (
        blend.sha256(FILES["source"]) == E5
        and blend.sha256(FILES["early"]) == CHECKPOINT
    )
    pack = torch.load(FILES["source"], map_location="cpu", weights_only=True, mmap=True)
    return pack, choice


def prepare():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    pack, choice = snapshot()
    epoch = STUDENT / "epoch-5.pt"
    raw = torch.load(epoch, map_location="cpu", weights_only=True, mmap=True)
    mean = torch.load(FILES["early"], map_location="cpu", weights_only=True, mmap=True)
    assert pack["model"].keys() == raw.keys() == mean.keys()
    for k, v in raw.items():
        assert torch.equal(pack["model"][k], v)
    code = torch.load(
        STUDENT / "early.pt", map_location="cpu", weights_only=True, mmap=True
    )
    assert code["config"] == pack["config"]
    report = {
        "selection": choice,
        "selection_sha256": blend.sha256(DEST / "selection.json"),
        "source_sha256": E5,
        "mean_sha256": CHECKPOINT,
        "epoch5_raw_sha256": blend.sha256(epoch),
        "matching_state_tensors": len(raw),
        "different_weights_mean_vs_epoch5": sum(
            not torch.equal(mean[k], v) for k, v in raw.items()
        ),
    }
    old = json.loads((DEST / "results.json").read_text())
    checked = json.loads((TREE / "verified/receipt.json").read_text())
    tree = lgb.Booster(model_file=str(TREE / "residual.lgb"))
    assert blend.sha256(TREE / "residual.lgb") == checked["model_sha"]
    _, _, waves = temporal_split()
    outputs = {}
    for split in ("val", "test"):
        tab, off, n, g = layout(split)
        x, ns, native, fields, rows = matrix(split, tab, teacher_members(split))
        assert fields == tree.feature_name()
        np.testing.assert_array_equal(rows, np.arange(len(g)))
        np.testing.assert_array_equal(ns, n)
        delta = zscore(
            native + tree.predict(x, num_threads=1).astype("f4"), n
        ) - zscore(native, n)
        del x
        path = OUT / f"{split}-tree-delta.npy"
        write_array(path, delta)
        outputs[str(path)] = blend.sha256(path)
        models = {
            "early": zscore(zscore(np.load(SOURCE / f"early-{split}.npy"), n), n),
            "source": zscore(zscore(np.load(STUDENT / f"source-{split}.npy"), n), n),
        }
        for stage in ("oof", "temporal") if split == "val" else ("test",):
            path = OUT / f"{stage}-shared.npy"
            common = 0.875 * zscore(np.load(ANCHOR / f"{stage}.npy"), n)
            write_array(path, common)
            outputs[str(path)] = blend.sha256(path)
            if split == "val":
                y = np.load(blend.FLAT / "val/cand_target.npy")
                mask = np.ones(len(n), bool) if stage == "oof" else waves["late"]
                reproduced = {
                    k: float(
                        ndcg_per_feed(common + 0.125 * v + 0.125 * delta, y, off, n)[
                            mask
                        ].mean()
                    )
                    for k, v in models.items()
                }
                for k, v in reproduced.items():
                    np.testing.assert_allclose(v, old[stage][k], atol=2e-10, rtol=0)
                report[stage] = reproduced
    report["shared_inputs_sha256"] = outputs
    json_out(OUT / "source-audit.json", report)
    json_out(Path(__file__).with_name("source-audit.json"), report)
    print("verified source", len(raw), report["oof"], report["temporal"], flush=True)


if __name__ == "__main__":
    prepare()
