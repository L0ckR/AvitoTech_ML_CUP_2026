"""Score the frozen production rank itself, before fitting on any randomized click."""

import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, layout
from ..dec04_readout.ridge import bootstrap, score
from ..dec04_signal.competition import load
from ..fdx_pilot import blend, verify
from .position import data
from .retrieve import OUT


def main():
    f, n, _, x, _ = data("val")
    _, _, _, g = layout("val")
    coef = np.load(OUT / "position.npz")
    ts, us, ids = [f[k].to_numpy() for k in ("timestamp", "user_id", "feed_id")]
    y = load("val", "cand_target")
    key = np.column_stack([ids[g], load("val", "cand_item_id")])
    label = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, key
    )
    official, sig = validation.organizer_scorer(C / "baseline.zip")
    r = dict(organizer=sig, waves={})
    nh = np.load(OUT / "val-neighbors.npz")["docs"]
    both = (nh[:, :, 0] >= 0).all(1)
    masks = dict(
        all=np.full(len(n), True),
        early=(ts > validation.FIT_END) & (ts <= validation.TUNE_END),
        late=ts > validation.TUNE_END,
        late_both_halves=(ts > validation.TUNE_END) & both,
    )
    by = {}
    for key in ("scalar", "control", "single", "joint", "placebo"):
        p = x @ coef[key]
        by[key] = score(n, y, p)
        v = official(
            label.select("feed_id", "target").with_columns(pl.Series("score", p))
        )
        np.testing.assert_allclose(v["ndcg"], by[key].mean(), atol=1.0e-10, rtol=0.0)
    for name, mask in masks.items():
        d = (by["joint"] - by["control"])[mask]
        r["waves"][name] = dict(
            feeds=int(mask.sum()),
            ndcg={k: float(v[mask].mean()) for k, v in by.items()},
            joint_vs_control=float(d.mean()),
            ci95=bootstrap(d, us[mask], ids[mask], 27626),
        )
    (OUT / "standalone.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r, flush=True)


if __name__ == "__main__":
    main()
