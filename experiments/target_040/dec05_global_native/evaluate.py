"""Measure the source-only averaged global-panel FDX pair and its fixed ensemble."""

import json
from pathlib import Path

import numpy as np
import torch

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .panel import ARMS, E125, FDX, HISTORY64, MIX, OUT


def source_check(arm, info):
    path = FDX / f"exam-{arm}"
    fit = json.loads((path / "source.json").read_bytes())
    if (
        fit["selected_fidx_sha256"] != info["source_fidx_sha256"]
        or fit["source_seed"] != 4519
        or fit["source_train_feeds"] != 160000
        or fit["epochs"] != 5
        or fit["width"] != 192
    ):
        raise ValueError(f"{arm}: source training or seed differs")
    if (
        len(fit["columns"]) != 20
        or not all(c.startswith("ctx_") for c in fit["columns"])
        or "teachers" in fit
    ):
        raise ValueError("Unexpected FDX feature or teacher")
    state = torch.load(path / "swa.pt", map_location="cpu", weights_only=True)
    reference = torch.load(path / "epoch-3.pt", map_location="cpu", weights_only=True)
    files = {}
    for e in (3, 4, 5):
        ck = path / f"epoch-{e}.pt"
        files[e] = ridge.digest(ck)
        if e == 3:
            continue
        other = torch.load(ck, map_location="cpu", weights_only=True)
        for k, x in reference.items():
            if x.is_floating_point():
                x.lerp_(other[k], 1 / (e - 2))
    if reference.keys() != state["model"].keys() or any(
        not torch.equal(x, state["model"][k]) for k, x in reference.items()
    ):
        raise ValueError("Averaged checkpoint disagrees with epochs 3, 4 and 5")
    return {
        "fit_sha256": ridge.digest(path / "source.json"),
        "swa_sha256": ridge.digest(path / "swa.pt"),
        "epochs_sha256": files,
        "source_metrics": fit["variants"],
        "columns": fit["columns"],
    }


def main():
    panel = json.loads((OUT / "panel.json").read_bytes())
    old = json.loads((MIX / "results.json").read_bytes())
    val, g, labels, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy()
    nt = test["M"].to_numpy()
    y = labels["target"].to_numpy()
    u, f = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    masks = {**masks, "early_disjoint": clean}
    rep = {
        "source": panel,
        "training": {},
        "metrics": {},
        "paired": {},
        "submissions": {},
        "input_sha256": {},
    }
    for arm in ARMS:
        rep["training"][arm] = source_check(arm, panel["arms"][arm])
    by = {}
    for split, sizes in (("val", n), ("test", nt)):
        inputs = {}

        def read(p, sizes=sizes, inputs=inputs):
            x = np.load(p)
            if x.shape != (sizes.sum(),) or not np.isfinite(x).all():
                raise ValueError(f"Bad candidate order/length in {p}")
            inputs[str(p)] = ridge.digest(p)
            return x

        pred = {arm: read(FDX / f"exam-{arm}/swa-{split}.npy") for arm in ARMS}
        pred["fdx_pair"] = 0.5 * sum(ridge.zscore(pred[a], sizes) for a in ARMS)
        tree = 0.5 * sum(
            normalize(read(HISTORY64 / f"{a}-65536/{split}.npy"), sizes) for a in ARMS
        )
        e = 0.5 * sum(
            ridge.zscore(read(E125 / f"scaled-98304-e4/{a}/{split}.npy"), sizes)
            for a in ARMS
        )
        pred["previous_quarter"] = 0.5 * (tree + e)
        pred["fixed"] = 0.5 * (pred["fdx_pair"] + pred["previous_quarter"])
        for arm in ARMS:
            pred[f"{arm}_plus_quarter"] = 0.5 * (
                ridge.zscore(pred[arm], sizes) + pred["previous_quarter"]
            )
        # A same-weight replacement tests the contribution of the two E125 and two trees.
        pred["fdx_and_trees"] = 0.5 * (pred["fdx_pair"] + tree)
        pred["fdx_and_e125"] = 0.5 * (pred["fdx_pair"] + e)
        rep["input_sha256"][split] = inputs
        if split == "val":
            for k, logits in pred.items():
                metric, signature = scores.official_report(
                    labels, logits, val, g, masks
                )
                per = ridge.score(n, y, logits)
                for w, m in masks.items():
                    np.testing.assert_allclose(
                        per[m].mean(), metric[w], atol=2e-10, rtol=0
                    )
                rep["metrics"][k] = metric
                if k in ("fdx_pair", "fixed"):
                    write_array(OUT / f"{k}-val.npy", logits)
                by[k] = per
            rep["organizer"] = signature
            for w, x in old["metrics"]["98304_fixed"]["history64_quarter"].items():
                np.testing.assert_allclose(
                    rep["metrics"]["previous_quarter"][w], x, atol=2e-10, rtol=0
                )
        else:
            np.testing.assert_array_equal(
                pred["previous_quarter"],
                np.load(MIX / "fixed-history64_quarter-test.npy"),
            )
            for k in ("fdx_pair", "fixed"):
                write_array(OUT / f"{k}-test.npy", pred[k])
                rep["submissions"][k] = blend.serialize_submission(
                    OUT / f"{k}-submission.parquet", pred[k], keys, blend.TEMPLATE
                )
    for k, b in (
        ("adapted", "uniform"),
        ("fixed", "previous_quarter"),
        ("fixed", "fdx_pair"),
        ("fixed", "adapted_plus_quarter"),
        ("fixed", "uniform_plus_quarter"),
        ("fdx_and_trees", "previous_quarter"),
        ("fdx_and_e125", "previous_quarter"),
    ):
        rep["paired"][f"{k}_vs_{b}"] = {
            w: blend.pair(by[k][m], by[b][m], u[m], f[m]) for w, m in masks.items()
        }
    json_out(OUT / "results.json", rep)
    json_out(Path(__file__).with_name("results.json"), rep)
    print(rep["metrics"], rep["submissions"], flush=True)


if __name__ == "__main__":
    main()
