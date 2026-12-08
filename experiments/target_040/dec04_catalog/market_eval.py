"""Measure source-trained regional transfer against recoverable numeric preferences and frozen controls."""

import argparse
import numpy as np
from experiments.target_040.dec04_readout.ridge import fit, zscore
from experiments.target_040.dec04_transition import evaluate as ev
from .catalog import OUT
from .evaluate import REFERENCES


def design(split, n, anchor):
    market = np.load(OUT / f"market-{split}.npy", mmap_mode="r")
    baseline = np.load(OUT / f"{split}-features.npy", mmap_mode="r")
    x = np.column_stack([market, baseline[:, :16], baseline[:, 20:24]])
    x = np.column_stack([np.clip(zscore(x[:, j], n), -4, 4) for j in range(x.shape[1])])
    return np.column_stack((x, x * np.tanh(anchor[:, None]))).astype("f4")


def weight(arm, stats):
    h, g, f = stats
    if arm == "source_only":
        w = np.zeros(len(g), "f4")
        w[[1, 2, 6]] = [0.2, 0.6, 0.2]
        return w
    ids = {
        "transfer": range(8),
        "transfer_with_history": range(28),
        "rank_interactions": range(56),
    }[arm]
    c = np.array(ids)
    w = np.zeros(len(g), "f4")
    w[c] = fit((h[np.ix_(c, c)], g[c], f), len(c), 0.5)
    return w


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("references", nargs="+", choices=REFERENCES)
    for name in p.parse_args().references:
        ev.main(
            name,
            references=REFERENCES,
            out_root=OUT / "market-readout",
            feature_fn=design,
            arms=(
                "source_only",
                "transfer",
                "transfer_with_history",
                "rank_interactions",
            ),
            coefficient=weight,
            diagnostic_columns=(0, 1, 2, 3, 7),
            diagnostic_arms=("source_only", "transfer") if name == "historical" else (),
        )
