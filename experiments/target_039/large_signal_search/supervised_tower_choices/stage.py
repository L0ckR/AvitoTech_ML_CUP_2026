"""Prepare exposure labels and frozen, directed event-to-candidate similarity matrices."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from ..all_shards_boost.stage import WORK as CACHE, PARTS, stage as stage_common
from ..full_list_sampling.data import WORK as SAMPLE
from ..item_pair_towers.data import CUT, ROSTER
from ..item_pair_towers.evaluate import load_model
from ..market.graph import RAW_TRAIN, RAW_VAL, embeddings

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-supervised-tower-choices")
TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test")
KINDS = ["native", "real_xy", "real_yx", "sham_xy", "sham_yx"]


def metadata(split):
    source = split == "source"
    chunks = []
    if source:
        roster = pl.read_parquet(ROSTER / "roster.parquet")
        recent = roster.filter(pl.col("timestamp") > CUT)
        feed = recent["feed_id"].to_numpy()
        assert not np.intersect1d(
            recent["user_id"], roster.filter(pl.col("timestamp") <= CUT)["user_id"]
        ).size
    for s in ["old", "added"] if source else [split]:
        if not (CACHE / s / "done").exists():
            stage_common(s)
        with np.load(PARTS[s]) as z:
            if source:
                with np.load(SAMPLE / (s + ".npz")) as archive:
                    take = np.flatnonzero(np.isin(z["feed"], feed) & archive["valid"])
                    ix = archive["idx"][take]
                    valid = ix >= 0
                    keys = ix[valid]
                assert np.all(z["timestamp"][take] > CUT)
                assert np.array_equal(
                    z["target"][take][valid],
                    np.load(CACHE / s / "y.npy", mmap_mode="r")[keys],
                )
                y = z["target"][take][valid]
                size = valid.sum(1)
            else:
                take = np.arange(len(z["feed"]))
                size = np.diff(z["offset"])
                keys = slice(None)
                y = z["target"] if split == "val" else np.zeros(size.sum(), "i1")
            row = {
                k: z[k][take]
                for k in (
                    "feed",
                    "uid",
                    "timestamp",
                    "hist_idx",
                    "hcat",
                    "htype",
                    "hsource",
                )
            }
            for k in ["cand_idx", "cat"]:
                row[k] = z[k][take][valid] if source else z[k]
            row["base"] = np.load(CACHE / s / "x.npy", mmap_mode="r")[keys].astype("f2")
            row["pos"] = (
                np.load(CACHE / s / "pos-cell.npy", mmap_mode="r")[keys]
                if source
                else np.zeros(len(y), "i2")
            )
            row["target"] = y
            row["size"] = size
            if source:
                assert np.array_equal(row["base"][:, 5], row["cat"])
                assert np.array_equal(
                    z["raw"][take][valid][::97], row["base"][::97, :5]
                )
            if not source:
                row["item"] = z["item"]
        chunks.append(row)
    d = {k: np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    del chunks
    if source:
        assert len(np.unique(d["uid"])) == len(d["feed"]) and np.all(d["uid"] > 0)
    out = WORK / split
    out.mkdir(parents=True, exist_ok=True)
    for k, a in d.items():
        np.save(out / (k + ".npy"), a)
    counts = dict(
        feeds=len(d["feed"]),
        candidates=len(d["cat"]),
        events=int((d["hcat"] >= 0).sum()),
    )
    print(split, counts, flush=True)
    return counts


@torch.inference_mode()
def similarities(split):
    root = RAW_TRAIN if split == "source" else RAW_VAL if split == "val" else TEST
    raw = embeddings(root)
    folder = WORK / split
    load = lambda name: np.load(folder / (name + ".npy"), mmap_mode="r")
    cx = load("cand_idx")
    hx = load("hist_idx")
    unique = np.unique(np.concatenate((cx, hx.ravel())))
    unique = unique[unique >= 0]
    assert unique[-1] < len(raw)
    lookup = np.zeros(len(raw) + 1, "i4")
    lookup[unique + 1] = np.arange(1, len(unique) + 1, dtype="i4")
    c = lookup[cx + 1]
    h = lookup[hx + 1]
    off = np.r_[0, np.cumsum(load("size"))]
    out = np.lib.format.open_memmap(
        folder / "sim.npy", mode="w+", dtype="i1", shape=(len(c), 5, h.shape[1])
    )
    for idx, arm in enumerate(("raw", "real", "sham")):
        net = load_model("neural2", arm, "cuda")
        dim = 128 if arm == "raw" else 64
        xb = np.zeros((len(unique) + 1, dim), "f2")
        yb = xb if arm == "raw" else np.zeros_like(xb)
        for j in range(0, len(unique), 32768):
            selected = unique[j : j + 32768]
            u = torch.from_numpy(raw[selected]).cuda()
            valid = torch.any(u != 0, dim=1)
            x = (
                F.normalize(u.float(), dim=1)
                if arm == "raw"
                else net.encode(u, 0) * valid[:, None]
            )
            xb[j + 1 : j + len(selected) + 1] = x.cpu().numpy()
            if arm != "raw":
                yb[j + 1 : j + len(selected) + 1] = (
                    (net.encode(u, 1) * valid[:, None]).cpu().numpy()
                )
        for j in range(0, len(h), 1024):
            stop = min(j + 1024, len(h))
            ids = h[j:stop]
            a, b = off[j], off[stop]
            cand = c[a:b]
            hr = torch.from_numpy(xb[ids]).cuda()
            dest = torch.from_numpy(yb[cand]).cuda()
            hrev = hr if arm == "raw" else torch.from_numpy(yb[ids]).cuda()
            crev = dest if arm == "raw" else torch.from_numpy(xb[cand]).cuda()
            qi = torch.from_numpy(
                np.repeat(np.arange(stop - j), np.diff(off[j : stop + 1]))
            ).cuda()
            mask = torch.from_numpy(
                (cand[:, None] > 0)
                & (ids[qi.cpu().numpy()] > 0)
                & (ids[qi.cpu().numpy()] != cand[:, None])
            ).cuda()
            # Equal lookup indices, sentinel rows and zero-norm vectors are invalid event-to-item pairs.
            mask &= hr.abs().sum(-1)[qi] > 0
            mask &= (dest.abs().sum(-1) > 0)[:, None]
            variants = (
                [(dest, hr, 0)]
                if arm == "raw"
                else [(dest, hr, 2 * idx - 1), (crev, hrev, 2 * idx)]
            )
            for v, u, column in variants:
                pieces = []
                for t in range(0, len(qi), 8192):
                    sl = slice(t, t + 8192)
                    score = torch.bmm(u[qi[sl]], v[sl, :, None]).squeeze(-1)
                    pieces.append(
                        (score * 127)
                        .round()
                        .clamp(-127, 127)
                        .masked_fill(~mask[sl], -128)
                        .to(torch.int8)
                        .cpu()
                        .numpy()
                    )
                out[a:b, column, :] = np.concatenate(pieces)
        print(split, arm, "embeddings", len(unique), "rows", len(c), flush=True)
    out.flush()
    return len(unique)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["source", "val", "test"])
    args = p.parse_args()
    torch.set_num_threads(2)
    for s in args.splits:
        report = metadata(s)
        report["vector_indices"] = similarities(s)
        (HERE / (s + "-inventory.json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
