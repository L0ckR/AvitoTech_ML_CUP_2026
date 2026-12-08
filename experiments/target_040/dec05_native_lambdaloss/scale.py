"""Quantify the registered gradient scales on the 7,492 legal training slates at the archived source logits."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from ..dec04_ensemble.mixer import layout
from ..dec05_e125_packed.panel import digest, json_out
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split
from .loss import CE_WEIGHT, PAIR_SCALE
from .train import CE, CHECKPOINT, OUT


def main():
    selection = json.loads((CE / "source-selection.json").read_text())
    assert selection["chosen"] == "mean_epoch_1_2"
    archive = Path(selection["file"]).with_name("early-val.npy")
    assert selection["hashes"][selection["chosen"]]["weights"] == CHECKPOINT
    assert blend.sha256(archive) == selection["hashes"][selection["chosen"]]["val"]
    score = np.load(archive, mmap_mode="r")
    y = np.load(blend.FLAT / "val/cand_target.npy", mmap_mode="r")
    _, off, sizes, _ = layout("val")
    _, fit, _ = temporal_split()
    assert len(fit) == 7492
    norms = []
    for i in fit:
        m = sizes[i]
        a = score[off[i] : off[i] + m].astype("f8")
        hit = y[off[i] : off[i] + m].astype(bool)
        p, n = np.flatnonzero(hit), np.flatnonzero(~hit)
        ce = softmax(a) - hit / max(1, len(p))
        if not len(p):
            ce.fill(0)
        lam = np.zeros(m, "f8")
        if len(p) and len(n):
            order = np.lexsort((hit, -a))
            discount = 1 / np.log2(np.arange(m) + 2)
            dg = np.empty(m)
            dg[order] = discount
            w = np.abs(dg[p, None] - dg[n]) / discount[: len(p)].sum()
            delta = w * expit(a[n] - a[p, None]) * PAIR_SCALE / (len(n) * len(p))
            lam[p] = -delta.sum(1)
            lam[n] = delta.sum(0)
        mix = CE_WEIGHT * ce + (1 - CE_WEIGHT) * lam
        norms.append([np.abs(ce).sum(), np.abs(lam).sum(), np.abs(mix).sum()])
    v = np.asarray(norms) / 64
    out = {}
    for name, subset in (
        ("all", np.ones(len(fit), bool)),
        ("M<=32", sizes[fit] <= 32),
        ("33<=M<=128", (sizes[fit] > 32) & (sizes[fit] <= 128)),
        ("M>128", sizes[fit] > 128),
    ):
        ce, lam, hy = v[subset].T
        out[name] = {
            "feeds": int(subset.sum()),
            "mean_grad_l1": {
                "ce": float(ce.mean()),
                "scaled_lambda": float(lam.mean()),
                "hybrid": float(hy.mean()),
            },
            "weighted_lambda_to_ce_l1_contribution": float(
                (1 - CE_WEIGHT) * lam.sum() / (CE_WEIGHT * ce.sum())
            ),
            "median_lambda_to_ce_l1": float(np.median(lam / np.maximum(ce, 1e-12))),
        }
    report = {
        "scope": "unrepeated 7492 forward fit feeds, frozen source inference logits without dropout",
        "weights_sha256": CHECKPOINT,
        "score_sha256": blend.sha256(archive),
        "fit_sha256": digest(fit.astype("<i8")),
        "groups": out,
    }
    json_out(OUT / "source-gradient-scale.json", report)
    json_out(Path(__file__).with_name("source-gradient-scale.json"), report)
    print(out, flush=True)


if __name__ == "__main__":
    main()
