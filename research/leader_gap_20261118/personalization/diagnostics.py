"""Measure entity overlap and vector continuity without fitting a model."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from study import (
    HERE,
    ROOT,
    FIT_END,
    TUNE_END,
    parts,
    mem,
    norm,
    meta,
    checked_scores,
    per_feed_ndcg,
)


def anchor_items(path):
    df = (
        pl.scan_parquet(parts(path))
        .select("item_id", "item_id__embedding_idx", "category_id", "feed_id")
        .explode("item_id", "item_id__embedding_idx", "category_id")
        .filter(
            (pl.col("item_id") > 0)
            & (pl.col("item_id") % 97 == 0)
            & (pl.col("item_id__embedding_idx") >= 0)
        )
        .sort(["feed_id", "item_id__embedding_idx"])
        .unique("item_id", keep="first")
        .select("item_id", "item_id__embedding_idx", "category_id")
        .sort("item_id")
        .collect(engine="streaming")
    )
    return df


def hist(x):
    return dict(
        count=len(x),
        median=float(np.median(x)),
        q10=float(np.quantile(x, 0.1)),
        q90=float(np.quantile(x, 0.9)),
        mean=float(np.mean(x)),
    )


def compare(source, dest, sr, dr):
    a = source.join(dest, on="item_id", validate="1:1").sort("item_id")
    x = norm(mem(sr)[a["item_id__embedding_idx"].to_numpy()])
    y = norm(mem(dr)[a["item_id__embedding_idx_right"].to_numpy()])
    usable = x.any(1) & y.any(1)
    x, y, cat = x[usable], y[usable], a["category_id"].to_numpy()[usable]
    own = (x * y).sum(1)
    controls = []
    rng = np.random.default_rng(20261118)
    for c in np.unique(cat):
        idx = np.flatnonzero(cat == c)
        if len(idx) < 2:
            continue
        rng.shuffle(idx)
        controls.extend((x[idx] * y[np.roll(idx, 1)]).sum(1))
    return dict(
        common_ids=len(a),
        equal_vector_fraction=float(np.mean(np.max(np.abs(x - y), axis=1) < 1e-7)),
        same_item_cosine=hist(own),
        same_category_other_item_cosine=hist(controls),
    )


def main():
    tr = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
    va = Path("/tmp/avito-model-plan/real_val")
    te = Path("/tmp/avito-ml-cup-2026/neural-raw/test")
    prepared = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/train")
    source_ids = [
        meta(tr)["user_id"].unique().to_numpy(),
        pl.scan_parquet(sorted(prepared.glob("*.parquet")))
        .select("user_id")
        .unique()
        .collect(engine="streaming")["user_id"]
        .to_numpy(),
    ]
    base = checked_scores(
        ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet",
        labels=True,
    )
    ids, ndcg = per_feed_ndcg(
        *(base[k].to_numpy() for k in ("feed_id", "target", "score"))
    )
    metadata = meta(va).filter(pl.col("timestamp") > FIT_END)
    assert np.array_equal(ids, metadata["feed_id"].to_numpy())
    ids = metadata["user_id"].to_numpy()
    late = metadata["timestamp"].to_numpy() > TUNE_END
    ceilings = {}
    for source, name in zip(source_ids, ["train16", "train64"]):
        hit = (ids > 0) & np.isin(ids, source)
        ceilings[name] = {}
        for mask, split in [(late, "late"), (~late, "tune")]:
            affected = hit[mask]
            ceilings[name][split] = dict(
                feeds=len(affected),
                affected=int(affected.sum()),
                oracle_mean_delta=float(np.mean((1 - ndcg[mask]) * affected)),
                base_ndcg_affected=float(np.mean(ndcg[mask][affected])),
            )
    anchors = [anchor_items(f) for f in [tr, va, te]]
    alignment = {
        "train16_to_val": compare(anchors[0], anchors[1], tr, va),
        "val_to_test": compare(anchors[1], anchors[2], va, te),
    }
    (HERE / "diagnostics.json").write_text(
        json.dumps(dict(exact_user_oracle=ceilings, alignment=alignment), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
