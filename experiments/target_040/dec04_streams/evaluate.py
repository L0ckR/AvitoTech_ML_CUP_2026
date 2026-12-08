"""Measure latent stream assignment beyond the same raw pre-display affinities."""

import argparse
import numpy as np
from experiments.target_040.dec04_catalog.evaluate import REFERENCES as CATALOG_BASES
from experiments.target_040.dec04_ensemble.mixer import layout
from experiments.target_040.dec04_readout.ridge import CACHE, fit, zscore
from experiments.target_040.dec04_transition import evaluate as ev
from .model import OUT, K, FEATURE_NAMES

REFERENCES = {
    **CATALOG_BASES,
    "e125-source": (OUT / "raw-e125", CACHE / "dec04_neural/e125", "source"),
}


def export_e125_control():
    dst, source, tag = REFERENCES["e125-source"]
    dst.mkdir(exist_ok=True, parents=True)
    for split in ("val", "test"):
        _, _, n, _ = layout(split)
        z = zscore(np.load(source / f"{tag}-{split}.npy"), n)
        for name in ("oof-val", "temporal-val") if split == "val" else ("test",):
            np.save(dst / f"{name}.npy", z)


def design(split, n, anchor):
    sr = np.load(OUT / f"{split}-x.npy", mmap_mode="r")
    emitted = np.load(OUT / f"{split}-features.npy", mmap_mode="r")
    assert len(sr) == len(emitted) == n.sum()
    # Six raw family means and the fitted shared order score form the non-mixture control.
    means = np.empty((len(sr), K), "f4")
    for s in range(0, len(sr), 65536):
        vv = sr[s : s + 65536, :, :, 0].astype("f4")
        means[s : s + len(vv)] = vv.mean(2)
    smaller = np.column_stack([means, emitted[:, 1], emitted])
    small = np.column_stack(
        [np.clip(zscore(smaller[:, j], n), -4, 4) for j in range(smaller.shape[1])]
    )
    return np.column_stack([small, small * np.tanh(anchor[:, None])]).astype("f4")


BASE = K + 1
WIDTH = BASE + len(FEATURE_NAMES)
POL = (
    "single",
    "mixture_order",
    "source_click",
    "raw_control",
    "mixture",
    "rank_gated",
)


def weights(arm, stats):
    h, g, f = stats
    w = np.zeros(len(g), "f4")
    fixed = {"single": 6, "mixture_order": BASE, "source_click": WIDTH - 1}
    if arm in fixed:
        w[fixed[arm]] = 1.0
    else:
        end = {"raw_control": BASE, "mixture": WIDTH, "rank_gated": 2 * WIDTH}[arm]
        w[:end] = fit(stats, end, 0.5)
    return w


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("references", nargs="+", choices=REFERENCES)
    for r in p.parse_args().references:
        if r == "e125-source":
            export_e125_control()
        ev.main(
            r,
            references=REFERENCES,
            out_root=OUT,
            feature_fn=design,
            arms=POL,
            coefficient=weights,
            diagnostic_columns=(6, BASE, BASE + 2, WIDTH - 1),
            diagnostic_arms=(
                "single",
                "mixture_order",
                "source_click",
                "raw_control",
                "mixture",
            )
            if r in ("full-fdx", "e125-source")
            else ("raw_control", "mixture"),
        )
