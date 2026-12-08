"""Measure geographic and reconstructed numeric preferences against historical and strict anchors."""

import argparse
import numpy as np
import polars as pl
from experiments.target_040.dec04_ensemble.mixer import layout
from experiments.target_040.dec04_readout.ridge import CACHE, FLAT, fit, zscore
from experiments.target_040.dec04_transition import evaluate as ev
from experiments.target_040.dec04_transition.transition import HOST
from .catalog import OUT

REFERENCES = {
    "historical": ev.COMP["historical"],
    "strict": (
        HOST / "dec04_ensemble/strict-e125-source",
        CACHE / "dec04_neural/e125",
        "source",
    ),
    "full-fdx": (OUT / "raw-control", CACHE / "fdx-pilot-all", "fdx"),
}
ARMS = (
    "prior_only",
    "numeric_preferences",
    "region_preferences",
    "full",
    "rank_interactions",
)


def design(split, n, anchor):
    x = np.load(OUT / f"{split}-features.npy", mmap_mode="r")
    region = np.load(OUT / f"{split}-candidate-regions.npy")
    g = np.repeat(np.arange(len(n), dtype="i4"), n)
    data = {
        "g": g,
        "r": region,
        "f1": np.load(FLAT / split / "cand_f1.npy"),
        "f4": np.load(FLAT / split / "cand_f4.npy"),
        "f5": np.load(FLAT / split / "cand_f5.npy"),
        "anchor": anchor,
    }
    tab = pl.DataFrame(data)
    local = tab.select(
        [
            pl.len().over("g", "r").alias("m"),
            *[
                pl.col(k).rank("average").over("g", "r").alias(k)
                for k in ("f1", "f4", "f5", "anchor")
            ],
        ]
    ).to_numpy()
    overall = tab.select(
        [pl.col(k).rank("average").over("g") for k in ("f1", "f4", "f5", "anchor")]
    ).to_numpy()
    m = local[:, :1]
    direct = (
        ((local[:, 1:] - 0.5) / m - (overall - 0.5) / n[g, None])
        * np.maximum(m - 1, 0)
        / (m + 4)
    )
    direct[region < 0] = 0.0
    # An interaction tests whether a strong candidate within its inferred local market matters more to buyers with that market in their recent history.
    xx = np.column_stack([x, direct, direct * np.tanh(x[:, 20, None])])
    xx = np.column_stack(
        [np.clip(zscore(xx[:, j], n), -4, 4) for j in range(xx.shape[1])]
    )
    return np.column_stack([xx, xx * np.tanh(anchor[:, None])]).astype("f4")


def weight(arm, stats):
    h, g, f = stats
    columns = {
        "prior_only": range(16, 20),
        "numeric_preferences": range(16),
        "region_preferences": range(20, 32),
        "full": range(32),
        "rank_interactions": range(64),
    }[arm]
    c = np.array(columns)
    w = np.zeros(len(g), "f4")
    w[c] = fit((h[np.ix_(c, c)], g[c], f), len(c), 0.5)
    return w


def control():
    dst = OUT / "raw-control"
    dst.mkdir(exist_ok=True, parents=True)
    for split in ("val", "test"):
        _, off, n, g = layout(split)
        raw = np.load(CACHE / "fdx-pilot-all" / f"fdx-{split}.npy")
        z = zscore(raw, n)
        for tag in ("oof-val", "temporal-val") if split == "val" else ("test",):
            np.save(dst / f"{tag}.npy", z)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("references", nargs="+", choices=REFERENCES)
    args = p.parse_args()
    control()
    for name in args.references:
        ev.main(
            name,
            references=REFERENCES,
            out_root=OUT,
            feature_fn=design,
            arms=ARMS,
            coefficient=weight,
            diagnostic_columns=(1, 5, 20, 21, 27),
            diagnostic_arms=("prior_only", "numeric_preferences", "region_preferences")
            if name == "historical"
            else (),
        )
