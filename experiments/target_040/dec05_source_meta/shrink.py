"""Use the separate early buyer cohort to shrink the signed residual towards the convex pool."""

import argparse
import json

import numpy as np

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from .roster import directory

STEPS = (0.0, 0.03125, 0.125, 0.5, 1.0)


def main(student=False):
    out = directory(student)
    v, g, labels, _, keys, masks, clean = split_data()
    u, f = v["user_id"].to_numpy(), v["feed_id"].to_numpy()
    y, n = labels["target"].to_numpy(), v["M"].to_numpy()
    fold = buyer_fold(u, f, 5)
    p, s = (
        {
            mode: np.load(out / f"{arm}-{mode}.npy")
            for mode in ("oof", "temporal", "test")
        }
        for arm in ("positive", "signed")
    )

    def choose(mask):
        rr = mask[g]
        ns = n[mask]
        a = p["temporal"][rr]
        d = s["temporal"][rr] - a
        grid = {k: float(ridge.score(ns, y[rr], a + k * d).mean()) for k in STEPS}
        return max(grid, key=grid.get), grid

    step, grid = choose(clean)
    oof = np.empty_like(p["oof"])
    parts = []
    for k in range(5):
        sk, _ = choose(clean & (fold != k))
        rr = (fold == k)[g]
        parts.append(sk)
        oof[rr] = p["oof"][rr] + sk * (s["oof"][rr] - p["oof"][rr])
    area = out / "shrunk"
    area.mkdir(exist_ok=True)
    rec = {
        "early_step": step,
        "grid": grid,
        "outside_fold_steps": parts,
        "metrics": {},
        "paired_vs_positive": {},
    }
    for mode, name, pred in (
        ("oof", "all", oof),
        ("temporal", "late", p["temporal"] + step * (s["temporal"] - p["temporal"])),
    ):
        m = masks[name]
        per = ridge.score(n, y, pred)
        pc = ridge.score(n, y, p[mode])
        met, rec["organizer"] = scores.official_report(labels, pred, v, g, {name: m})
        np.testing.assert_allclose(per[m].mean(), met[name], rtol=0, atol=2e-10)
        rec["metrics"].update(met)
        rec["paired_vs_positive"][name] = blend.pair(per[m], pc[m], u[m], f[m])
        np.save(area / f"{mode}.npy", pred)
    pt = p["test"] + step * (s["test"] - p["test"])
    np.save(area / "test.npy", pt)
    rec["submission"] = blend.serialize_submission(
        area / "submission.parquet", pt, keys, blend.TEMPLATE
    )
    (area / "result.json").write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    print(rec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--student", action="store_true")
    main(p.parse_args().student)
