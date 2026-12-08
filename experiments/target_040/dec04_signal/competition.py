"""Allocate each pre-impression event to alternatives present in the current candidate set."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

CACHE = Path(".cache/target040")
OUT = CACHE / "dec04_signal"
FLAT = CACHE / "reference-inputs/flat"
RAW = CACHE / "raw/competition"
FEATURES = (
    "history_max",
    "history_kernel_mass",
    "recent_kernel_mass",
    "user_cosine",
    "voting_soft",
    "voting_sharp",
    "recent_voting",
    "engaged_voting",
    "source_one_voting",
    "same_category_voting",
    "rare_event_voting",
    "crowding_adjusted_voting",
    "uncontested_match",
)


def load(split, field):
    return np.load(FLAT / split / (field + ".npy"), mmap_mode="r")


def normalized(emb):
    x = emb.astype("f4")
    return x / np.maximum(np.sqrt(np.einsum("ij,ij->i", x, x))[:, None], 1)


def votes(probability, weights):
    return np.log(np.maximum(probability @ weights, 1.0e-7))


def feature_set(split):
    feeds = pl.read_parquet(FLAT / split / "feeds.parquet")
    assert np.array_equal(feeds["fidx"].to_numpy(), np.arange(len(feeds)))
    cand_id, hist_id, cat, hcat, cidx, hidx, kinds, source, user = [
        load(split, k)
        for k in (
            "cand_item_id",
            "hist_item_id",
            "cand_category_id",
            "hist_category_id",
            "cand_emb_idx",
            "hist_emb_idx",
            "hist_event_type",
            "hist_event_source",
            "user_emb",
        )
    ]
    path = RAW / split / "item_embeddings"
    shape = json.loads((path / "data.meta").read_text())["shape"]
    emb = np.memmap(path / "data.memmap", mode="r", dtype="i1", shape=tuple(shape))
    result = np.zeros((len(cand_id), len(FEATURES)), "f4")
    for i, n, h, a, b in feeds.select(
        "fidx", "M", "H", "cand_off", "hist_off"
    ).iter_rows():
        c, hist = slice(a, a + n), slice(b, b + h)
        idx = cidx[c]
        items = normalized(emb[np.maximum(idx, 0)])
        items[idx < 0] = 0
        result[c, 3] = items @ normalized(user[i : i + 1])[0]
        if not h:
            continue
        _, first = np.unique(hist_id[hist], return_index=True)
        first = np.sort(first[(hist_id[hist][first] > 0) & (hidx[hist][first] >= 0)])
        if not len(first):
            continue
        history = normalized(emb[hidx[hist][first]])
        sim = items @ history.T
        top = sim.max(0)
        common = np.exp(18 * (sim - top[None, :]))
        sharp = np.square(common)
        # For an event far from every candidate a no-match option retains most of its mass.
        prob = common / (common.sum(0) + np.exp(18 * (0.52 - top)))[None, :]
        high = sharp / (sharp.sum(0) + np.exp(36 * (0.52 - top)))[None, :]
        recent = np.exp(-first / 22).astype("f4")
        strong = (0.2 + 0.8 * (kinds[hist][first] != 1)).astype("f4")
        src = (0.2 + 0.8 * (source[hist][first] == 1)).astype("f4")
        matched = cat[c, None] == hcat[hist][first][None, :]
        ones = np.ones(len(first), "f4")
        absolute = np.exp(18 * (sim - 0.55))
        result[c, 0] = sim.max(1)
        result[c, 1] = votes(absolute, ones)
        result[c, 2] = votes(absolute, recent)
        result[c, 4] = votes(prob, ones)
        result[c, 5] = votes(high, ones)
        result[c, 6] = votes(prob, recent)
        result[c, 7] = votes(prob, strong)
        result[c, 8] = votes(prob, src)
        result[c, 9] = votes(prob * (0.05 + 0.95 * matched).astype("f4"), ones)
        # Inverse density of similar events in this user's history weights repeated intent clusters down.
        hh = history @ history.T
        event_weight = 1 / (1 + np.exp(12 * (hh - 0.70)).sum(0) / np.exp(3.6))
        result[c, 10] = votes(prob, event_weight)
        # A first assignment estimates how crowded each alternative is; one new assignment
        # divides its weight by previous mass and permits different intents to share the slate.
        row_mass = np.maximum(prob.sum(1), 0.01)
        damp = common / np.sqrt(row_mass[:, None])
        reassigned = damp / (damp.sum(0) + np.exp(18 * (0.52 - top)))[None, :]
        result[c, 11] = votes(reassigned, ones)
        result[c, 12] = np.log(np.maximum(prob.max(1), 1.0e-7))
    assert np.isfinite(result).all()
    OUT.mkdir(exist_ok=True, parents=True)
    np.save(OUT / (split + "-features.npy"), result)
    print(split, result.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "test"])
    args = parser.parse_args()
    feature_set(args.split)
