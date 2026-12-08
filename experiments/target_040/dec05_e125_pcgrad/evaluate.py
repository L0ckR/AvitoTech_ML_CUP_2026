"""Score PCGrad and both controls on all official feeds and on the chronological late wave."""

import gc
import json
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from avito_ranker.data import loader
from avito_ranker.data.flatten import read_feeds
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_neural.content import RAW
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .train import ARMS, OUT, network

ANCHORS = {
    "strict_cohort": (
        OUT.parent / "dec04_native/panel-density160/covis/comparison",
        "strict_gradient",
    ),
    "historical": (OUT.parent / "dec05_gradient/e125", "historical"),
}
WEIGHT = 1 / 16


def split_cpu(which):
    n = int(read_feeds(which)["M"].sum())
    with patch.object(
        loader,
        "_inputs_on_device",
        return_value=torch.empty((n, 0), dtype=torch.float16),
    ):
        return loader.load_split(which, RAW, "cpu", 256)


@torch.inference_mode()
def predict(which, arms, parent_reference=None):
    data = split_cpu(which)
    models = {}
    outputs = {}
    for arm in arms:
        p = OUT / arm / f"{which}.npy"
        if p.exists():
            continue
        model = network().eval()
        model.load_state_dict(
            torch.load(OUT / arm / "final.pt", map_location="cpu", weights_only=True)
        )
        models[arm] = model
        outputs[arm] = torch.full((data.n_candidates,), float("nan"))
    if not models:
        return
    parent = network().eval()
    # Group similar history lengths within each candidate-size bucket to save CPU padding.
    ordered = np.argsort(data.history_lengths, kind="stable")
    groups = data.plan_batches(ordered, 2048, 24)
    start = time.monotonic()
    for i, group in enumerate(groups):
        batch = data.gather(group)
        if parent_reference is not None and i in (0, len(groups) // 2, len(groups) - 1):
            v = parent(batch)[batch.candidate_mask].numpy()
            rows = batch.candidate_row[batch.candidate_mask].numpy()
            np.testing.assert_allclose(v, parent_reference[rows], atol=6e-5, rtol=2e-5)
        for arm, m in models.items():
            output = m(batch)
            data.scatter(outputs[arm], batch, output)
        if (i + 1) % 100 == 0:
            print(
                "predict",
                which,
                i + 1,
                len(groups),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    for arm, v in outputs.items():
        a = v.numpy()
        assert a.shape == (data.n_candidates,) and np.isfinite(a).all()
        write_array(OUT / arm / f"{which}.npy", a)


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("highest")
    base_fp32 = np.load(OUT.parent / "dec05_e125_parity/archive-fp32-val.npy")
    predict("val", ARMS, base_fp32)
    gc.collect()
    val, g, labels, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy().astype("i8")
    tn = test["M"].to_numpy().astype("i8")
    uid, feed = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    offsets = n.cumsum() - n
    masks["early_disjoint"] = clean

    def ensemble_metric(oof, forward):
        s1, signature = scores.official_report(
            labels, oof, val, g, {"all": masks["all"]}
        )
        s2, _ = scores.official_report(
            labels, forward, val, g, {k: masks[k] for k in ("late", "early_disjoint")}
        )
        vo, vt = [ndcg_per_feed(v, y, offsets, n) for v in (oof, forward)]
        np.testing.assert_allclose(
            [vo.mean(), vt[masks["late"]].mean(), vt[clean].mean()],
            [s1["all"], s2["late"], s2["early_disjoint"]],
            rtol=0,
            atol=2e-10,
        )
        return {**s1, **s2}, (vo, vt), signature

    def pair(lhs, rhs):
        return {
            k: blend.pair(
                lhs[i][masks[k]], rhs[i][masks[k]], uid[masks[k]], feed[masks[k]]
            )
            for k, i in (("all", 0), ("late", 1))
        }

    rep = dict(
        training={
            arm: json.loads((OUT / arm / "fit.json").read_text()) for arm in ARMS
        },
        panel=json.loads((OUT / "panel.json").read_text()),
        diagnostic=json.loads((OUT / "diagnostic.json").read_text()),
        weight=WEIGHT,
        raw={},
        paired={},
        anchors={},
        protocol="All arms run for the same single fixed epoch. All blends prespecify 6.25% and the fixed subtraction diagnostic uses 12.5% of the projected-minus-joint difference.",
    )
    assert len({j["init_sha256"] for j in rep["training"].values()}) == 1
    assert len({j["init_rng_sha256"] for j in rep["training"].values()}) == 1
    raw = {"parent": base_fp32, **{a: np.load(OUT / a / "val.npy") for a in ARMS}}
    by = {}
    for a, v in raw.items():
        rep["raw"][a], by[a], rep["organizer"] = ensemble_metric(v, v)
    for left, right in (
        ("click", "parent"),
        ("joint", "parent"),
        ("projected", "parent"),
        ("joint", "click"),
        ("projected", "joint"),
        ("projected", "click"),
    ):
        rep["paired"][left + "_minus_" + right] = pair(by[left], by[right])
    z = {a: normalize(v, n) for a, v in raw.items()}
    for fam, (folder, prefix) in ANCHORS.items():
        a, t = [
            normalize(np.load(folder / f"{prefix}-{k}.npy"), n)
            for k in ("oof", "temporal")
        ]
        sc, ref, _ = ensemble_metric(a, t)
        if fam == "strict_cohort":
            np.testing.assert_allclose(
                [sc["all"], sc["late"]],
                [0.38595891473824556, 0.3877965496463071],
                rtol=0,
                atol=2e-9,
            )
        report = rep["anchors"][fam] = dict(scores={"anchor": sc}, paired={})
        effects = {}
        for arm, zz in z.items():
            o = (1 - WEIGHT) * a + WEIGHT * zz
            f = (1 - WEIGHT) * t + WEIGHT * zz
            report["scores"][arm], effects[arm], _ = ensemble_metric(o, f)
            report["paired"][arm + "_minus_anchor"] = pair(effects[arm], ref)
        report["paired"]["projected_minus_joint"] = pair(
            effects["projected"], effects["joint"]
        )
        delta = 0.125 * (z["projected"] - z["joint"])
        report["scores"]["residual"], effect, _ = ensemble_metric(a + delta, t + delta)
        report["paired"]["residual_minus_anchor"] = pair(effect, ref)
        if all(
            report["paired"][name][k]["delta_ndcg"] > 0
            for k in ("all", "late")
            for name in ("projected_minus_anchor", "projected_minus_joint")
        ):
            predict("test", ["projected"])
            tbase = normalize(np.load(folder / f"{prefix}-test.npy"), tn)
            full = (1 - WEIGHT) * tbase + WEIGHT * normalize(
                np.load(OUT / "projected/test.npy"), tn
            )
            report["experimental_submission"] = blend.serialize_submission(
                OUT / f"{fam}-projected.parquet", full, keys, blend.TEMPLATE
            )
    for p in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(p, rep)
    print(rep["raw"], rep["paired"]["projected_minus_joint"], flush=True)


if __name__ == "__main__":
    run()
