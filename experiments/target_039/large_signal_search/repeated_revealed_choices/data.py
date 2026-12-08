"""Recover the same-category negative immediately preceding a positive in actual production exposures."""

from pathlib import Path
import numpy as np
import polars as pl
from ..shared_assortment.stage import FILES
from ..assortment_change.data import WORK as OLD
from ..market.graph import RAW_TRAIN as RAW_TRAIN, RAW_VAL, embeddings as embeddings
from ..organic_choices.data import CUT as CUT

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-repeated-revealed-choices")
F = ["f1", "f2", "f3", "f4", "f5"]
C = ["item_id", "category_id", "item_id__embedding_idx", "target", "pos", *F]


def ranks(flat):
    count = pl.len().over("feed_id", "category_id")
    return flat.with_columns(
        *(
            (
                pl.col(k)
                .fill_nan(None)
                .rank(method="average")
                .over("feed_id", "category_id")
                / (count + 1)
                - 0.5
            )
            .fill_null(0.0)
            .cast(pl.Float32)
            .alias(k)
            for k in F
        )
    )


def choose(flat):
    flat = ranks(flat).sort("feed_id", "category_id", "pos", "item_id")
    q, c, pos, y, i, ix = [
        flat[v].to_numpy()
        for v in [
            "feed_id",
            "category_id",
            "pos",
            "target",
            "item_id",
            "item_id__embedding_idx",
        ]
    ]
    keep = (ix >= 0) & (i > 0) & (c >= 0)
    j = np.maximum.accumulate(np.where((y == 0) & keep, np.arange(len(q)), -1))
    p = np.flatnonzero((y > 0) & keep & (j >= 0))
    m = j[p]
    delta = pos[p].astype(int) - pos[m]
    good = (
        (q[p] == q[m])
        & (c[p] == c[m])
        & (delta >= 1)
        & (delta <= 5)
        & (i[p] != i[m])
        & (ix[p] != ix[m])
    )
    p, m = p[good], m[good]
    return pl.DataFrame(
        {
            "feed_id": q[p],
            "category_id": c[p],
            **{
                name + side: flat[key].to_numpy()[r]
                for side, r in [("p", p), ("m", m)]
                for name, key in [
                    ("id", "item_id"),
                    ("ix", "item_id__embedding_idx"),
                    ("rank", "pos"),
                    *((x, x) for x in F),
                ]
            },
        }
    )


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "stage").mkdir(exist_ok=True)
    source, val = [
        pl.read_parquet(OLD / (name + "-pairs.parquet")) for name in ["source", "val"]
    ]
    raw = (
        pl.concat(
            [
                source["feed_id"],
                source["prior_feed"],
                source["donor_feed"],
                val["prior_feed"],
                val["donor_feed"],
            ]
        )
        .unique()
        .sort()
        .implode()
    )
    n = 0
    for j, f in enumerate(FILES):
        dest = WORK / "stage" / f"{j:03}.parquet"
        if dest.exists():
            continue
        z = (
            pl.scan_parquet(f)
            .filter(pl.col("feed_id").is_in(raw))
            .select("feed_id", *C)
            .collect()
        )
        if len(z):
            flat = z.explode(C)
            pairs = choose(flat)
            pairs.write_parquet(dest, compression="zstd")
            n += len(pairs)
        if j % 64 == 63:
            print("source", j + 1, n, flush=True)
    history = pl.read_parquet(str(WORK / "stage/*.parquet"))
    hist = (
        history.with_columns((pl.col("rankp") - pl.col("rankm")).alias("distance"))
        .sort("feed_id", "category_id", "distance", "rankp", "idp", "idm")
        .unique(["feed_id", "category_id"], keep="first", maintain_order=True)
        .drop("distance")
    )
    hist.write_parquet(WORK / "past.parquet")
    history.write_parquet(WORK / "choices.parquet")
    fields = [
        "feed_id",
        "item_id",
        "item_id__embedding_idx",
        "category_id",
        "target",
        *F,
    ]
    cur = ranks(
        pl.scan_parquet(str(RAW_VAL / "impressions/*.parquet"))
        .filter(pl.col("feed_id").is_in(val["feed_id"].implode()))
        .select(fields)
        .collect()
        .explode(fields[1:])
    ).sort("feed_id", "item_id")
    cur.write_parquet(WORK / "official.parquet")
    print(
        "past",
        len(hist),
        "source pairs",
        len(history),
        "official",
        len(cur),
        flush=True,
    )


if __name__ == "__main__":
    main()
