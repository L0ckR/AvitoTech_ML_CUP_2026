"""Encode full residual semantic IDs for the previously sampled real offers and history."""
import argparse
from pathlib import Path

import numpy as np

from research.semantic_ids_20261118.quantize import HERE as BOOK, encode, load_vectors
from ..choice_expert.data import RAW_TRAIN, RAW_VAL, WORK as CHOICE
from ..choice_scale.data import WORK as SCALE

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-basket-conditional")
SOURCES = {"old": CHOICE / "train.npz", "new": SCALE / "added.npz",
           "val": CHOICE / "val.npz", "test": CHOICE / "test.npz"}


def main(split):
    WORK.mkdir(exist_ok=True)
    source_names = ["old", "new"] if split == "train" else [split]
    root = {"train": RAW_TRAIN, "val": RAW_VAL, "test": RAW_TRAIN.parent / "test"}[split]
    embeddings = load_vectors(root)
    codes = np.full(len(embeddings) + 1, -2, dtype=np.int16)
    needed = np.zeros(len(embeddings) + 1, bool)
    for name in source_names:
        with np.load(SOURCES[name]) as data:
            for column in ["hist_idx", "cand_idx"]:
                indices = data[column]
                assert indices.min() >= -1 and indices.max() < len(embeddings)
                needed[indices] = True
    needed[-1] = False
    codes[-1] = -1
    with np.load(BOOK / "codebooks.npz") as book:
        books = [book["first"], book["second"]]
    for start in range(0, len(embeddings), 65536):
        indices = start + np.flatnonzero(needed[start:min(start+65536, len(embeddings))])
        encoded = encode(embeddings[indices], books)
        codes[indices] = np.where(encoded[:, 0] >= 0, 64*encoded[:, 0]+encoded[:, 1], -1)
    for name in source_names:
        with np.load(SOURCES[name]) as data:
            history = codes[data["hist_idx"]]
            offers = codes[data["cand_idx"]]
            assert history.min() >= -1 and offers.min() >= -1
            np.savez(WORK / (name + ".npz"), history=history, offers=offers)
    print(split, "distinct source indices", needed.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "val", "test"])
    main(parser.parse_args().split)
