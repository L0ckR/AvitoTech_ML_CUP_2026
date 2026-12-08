"""Export unpooled per-event affinity and identity-safe row keys for downstream supervised readouts."""

import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from .data import WORK, FILES, RAW_TRAIN
from .evaluate import load_model, content_projection, embeddings, RAW_VAL


def export(paths, root, output, device="cpu", roster=None):
    import torch

    if device == "cpu":
        torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    s = pl.scan_parquet(paths)
    schema = s.collect_schema()
    cols = [
        "feed_id",
        "user_id",
        "timestamp",
        "item_id",
        "item_id__embedding_idx",
        "category_id",
        "history__item_id",
        "history__item_id__embedding_idx",
    ]
    cols += [k for k in ("target", "pos") if k in schema]
    if roster is not None:
        chosen = pl.read_parquet(roster, columns=["feed_id"])["feed_id"].unique()
        s = s.filter(pl.col("feed_id").is_in(chosen.implode()))
    d = s.select(cols).sort("feed_id").collect()
    for k in ("history__item_id", "history__item_id__embedding_idx"):
        d = d.with_columns(pl.col(k).list.head(32))
    q = d.drop("history__item_id", "history__item_id__embedding_idx")
    cn = q["item_id"].list.len().to_numpy()
    q = q.with_columns(
        pl.int_ranges(0, pl.col("item_id").list.len(), dtype=pl.Int32).alias("slot")
    ).explode(
        "item_id",
        "item_id__embedding_idx",
        "category_id",
        "slot",
        *[k for k in ("target", "pos") if k in schema],
    )
    h = d.select("history__item_id", "history__item_id__embedding_idx")
    hn = h["history__item_id"].list.len().to_numpy()
    h = h.filter(pl.col("history__item_id").list.len() > 0)
    hitem = h["history__item_id"].explode().to_numpy()
    hi = h["history__item_id__embedding_idx"].explode().to_numpy()
    item = q["item_id"].to_numpy()
    ci = q["item_id__embedding_idx"].to_numpy()
    co = np.r_[0, cn.cumsum()]
    ho = np.r_[0, hn.cumsum()]
    keyfields = ["feed_id", "item_id"] + (["pos"] if "pos" in schema else []) + ["slot"]
    sorted_keys = (
        q.drop("item_id__embedding_idx").with_row_index("_source").sort(keyfields)
    )
    orig = sorted_keys["_source"].to_numpy()
    # destination[original row] is the row offset of the sorted on-disk matrix.
    dst = np.empty(len(q), "i4")
    dst[orig] = np.arange(len(q))
    sorted_keys.drop("_source").write_parquet(output / "keys.parquet")
    raw = embeddings(root)
    cu = np.unique(ci[ci >= 0])
    hu = np.unique(hi[hi >= 0])
    # Searchsorted only against split-specific embedding indices.
    cix = np.where(ci >= 0, np.searchsorted(cu, ci) + 1, 0)
    hix = np.where(hi >= 0, np.searchsorted(hu, hi) + 1, 0)
    bitunit = np.uint32(1) << np.arange(32, dtype="u4")
    mask = np.zeros(len(q), "u4")
    for arm in ("raw", "real", "sham"):
        m = load_model("neural2", arm, device)
        cvec = content_projection(raw, cu, m, arm, "y", device)
        hvec = content_projection(raw, hu, m, arm, "x", device)
        a = np.lib.format.open_memmap(
            output / f"{arm}.npy", mode="w+", dtype="f2", shape=(len(q), 32)
        )
        for j in range(len(d)):
            c = slice(co[j], co[j + 1])
            h = slice(ho[j], ho[j + 1])
            n = int(hn[j])
            if not n:
                continue
            x = hvec[hix[h]]
            y = cvec[cix[c]]
            positions = dst[c]
            scores = y @ x.T
            ok = (
                (item[c, None] != hitem[h][None, :])
                & (item[c, None] > 0)
                & (hitem[h][None, :] > 0)
            )
            ok &= np.any(x != 0, axis=1)[None, :] & np.any(y != 0, axis=1)[:, None]
            a[positions, :n] = np.where(ok, scores, 0.0).astype("f2")
            if arm == "raw":
                mask[positions] = np.sum(ok * bitunit[:n], axis=1, dtype="u4")
        a.flush()
    np.save(output / "valid-bits.npy", mask)
    receipt = dict(
        rows=len(q),
        feeds=len(d),
        sort=keyfields,
        files=[str(p) for p in paths],
        nonempty_candidates=int((mask != 0).sum()),
        chronological_order="h=0 newest raw event, no removal/compression of excluded slots",
        embedding_split=str(root),
        mask="uint32 valid-bits; (bits >> h) & 1. Invalid numeric entries are zero.",
        format="float16 .npy [row,32], in keys.parquet order; real/sham/raw cosine between candidate and each historical event",
    )
    (output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(str(output), receipt["rows"], receipt["feeds"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val", "train"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--shard", type=int)
    p.add_argument("--roster", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.split == "val":
        paths = sorted((RAW_VAL / "impressions").glob("*.parquet"))
        root = RAW_VAL
    else:
        root = RAW_TRAIN
        if a.shard is None and a.roster is None:
            raise ValueError(
                "Specify either a shard index or a feed_id roster for train"
            )
        paths = [FILES[a.shard]] if a.shard is not None else FILES
    out = (
        a.out
        if a.out is not None
        else WORK
        / ("events32-val" if a.split == "val" else f"events32-train-{a.shard}")
    )
    export(paths, root, out, a.device, a.roster)


if __name__ == "__main__":
    main()
