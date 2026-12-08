"""Recompute NDCG for fixed evaluation rosters with the competition's official implementation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.metrics import ndcg_per_feed

from ..fdx_pilot.adapt import temporal_split
from ..fdx_transfer.verify import OFFICIAL_ZIP
from ..validation import organizer_scorer
from .train import OUT


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    val, _, waves = temporal_split()
    all_feeds = np.ones(len(val), dtype=bool)
    masks = {"all": all_feeds, **waves, "held": waves["early"] | waves["late"]}
    sizes = val["M"].to_numpy()
    rows = np.repeat(val["feed_id"].to_numpy(), sizes)
    labels = read_flat("val", "cand_target")
    offsets = val["cand_off"].to_numpy()
    n_test = read_feeds("test")["M"].sum()
    official, signature = organizer_scorer(OFFICIAL_ZIP)
    result = {"official_scorer_sha256": signature, "models": {}}
    for model in args.models:
        folder = OUT.parent / model
        report = {}
        for variant in ["source", "source-fp32", "temporal", "oof"]:
            val_path, test_path = [folder / f"{variant}-{split}.npy" for split in ("val", "test")]
            if not val_path.exists() and not test_path.exists():
                continue
            fore, test = np.load(val_path), np.load(test_path, mmap_mode="r")
            assert fore.shape == labels.shape and test.shape == (n_test,)
            assert fore.dtype == test.dtype == np.float32
            assert np.isfinite(fore).all() and np.isfinite(test).all()
            by_feed = ndcg_per_feed(fore, labels, offsets, sizes)
            df = pl.DataFrame({"feed_id": rows, "target": labels, "score": fore})
            key = "held" if variant == "temporal" else "all"
            scope = masks[key]
            validated = official(df.filter(pl.Series(np.repeat(scope, sizes))))["ndcg"]
            np.testing.assert_allclose(validated, by_feed[scope].mean(), atol=1e-10, rtol=0.0)
            report[variant] = {
                "ndcg": {
                    name: float(by_feed[mask].mean())
                    for name, mask in masks.items()
                    if variant != "temporal" or name != "all"
                },
                "organizer": {key: validated},
                "val_sha256": digest(val_path),
                "test_sha256": digest(test_path),
            }
        if not report:
            raise ValueError(f"No scored model under {folder}")
        result["models"][model] = report
    path = Path(__file__).with_name("results.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    for model, variants in result["models"].items():
        print(model, {name: data["organizer"] for name, data in variants.items()}, flush=True)


if __name__ == "__main__":
    main()
