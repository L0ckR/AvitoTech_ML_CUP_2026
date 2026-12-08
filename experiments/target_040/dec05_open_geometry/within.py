"""Calibrate the magnitude of the within-category score estimated by category-matched menus."""

import json
from pathlib import Path

import numpy as np
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.metrics import ndcg_per_feed

from .data import OUT
from .model import NAMES, predict
from .report import evaluate

DEST = OUT / "within-category"
WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1.0)


def centered(raw, category, n):
    groups = np.repeat(np.arange(len(n), dtype="i8"), n) * (
        int(category.max()) + 1
    ) + category.astype("i8")
    assert np.min(category) >= 0
    _, ix = np.unique(groups, return_inverse=True)
    size = np.bincount(ix)
    delta = (raw - raw[:, 0, None]).astype("f4")
    for i in range(1, len(NAMES)):
        mu = np.bincount(ix, weights=delta[:, i]) / size
        delta[:, i] -= mu[ix].astype("f4")
    return delta


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    t = read_feeds("train")
    ids = np.load(OUT / "held-feeds.npy")
    sz = t["M"].to_numpy()[ids]
    off = sz.cumsum() - sz
    rr = np.arange(sz.sum()) + np.repeat(t["cand_off"].to_numpy()[ids] - off, sz)
    y = read_flat("train", "cand_target")[rr]
    cat = read_flat("train", "cand_category_id")[rr]
    times = t["timestamp"].to_numpy()[ids]
    is_fit = times < np.median(times)
    assert 0 < is_fit.sum() < len(is_fit)
    raw = predict("train", ids, emit=False)
    delta = centered(raw, cat, sz)
    base = raw[:, 0]
    scale = {}
    details = {}
    m = sz[is_fit]
    a = m.cumsum() - m
    rows = np.repeat(is_fit, sz)
    for i, key in enumerate(NAMES):
        grid = [
            float(ndcg_per_feed(base[rows] + w * delta[rows, i], y[rows], a, m).mean())
            for w in WEIGHTS
        ]
        w = WEIGHTS[int(np.argmax(grid))]
        scale[key] = w
        score = base + w * delta[:, i]
        per = ndcg_per_feed(score, y, off, sz)
        details[key] = {
            "weights": WEIGHTS,
            "calib": grid,
            "late": float(per[~is_fit].mean()),
            "weight": w,
        }
    receipt = {
        "source_calibration_feeds": int(is_fit.sum()),
        "later_source_feeds": int((~is_fit).sum()),
        "levels": details,
        "scale": scale,
    }
    (DEST / "calibration.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("within-category calibration", receipt, flush=True)

    def apply(split):
        n = read_feeds(split)["M"].to_numpy()
        raw = np.load(OUT / f"{split}.npy")
        d = centered(raw, read_flat(split, "cand_category_id"), n)
        np.save(
            DEST / f"{split}.npy",
            raw[:, 0, None]
            + d * np.array([scale[k] for k in NAMES], dtype="f4")[None, :],
        )

    apply("val")

    def apply_test():
        if not (OUT / "test.npy").is_file():
            predict("test")
        apply("test")

    evaluate(DEST, apply_test)
    results = json.loads((DEST / "results.json").read_text())
    results["within_category_source_calibration"] = receipt
    doc = json.dumps(results, indent=2) + "\n"
    (DEST / "results.json").write_text(doc)
    Path(__file__).with_name("within-results.json").write_text(doc)


if __name__ == "__main__":
    main()
