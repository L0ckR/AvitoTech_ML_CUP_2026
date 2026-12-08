"""Construct unordered covariates and disjoint permutation witnesses for the archived position teacher."""

import json
from pathlib import Path
import numpy as np
import polars as pl

from ..partial_shuffle.profile import SCORES
from ..partial_shuffle.tails import zscore

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-traffic-assignment")


def stats(frame):
    n = frame["category_id"].list.len().to_numpy().astype("i4")
    rows = np.repeat(np.arange(len(n), dtype="i4"), n)
    cat = frame["category_id"].explode().to_numpy().astype("i4")
    counts = np.bincount(rows * 64 + cat, minlength=len(n) * 64).reshape(-1, 64)
    market = counts.argmax(1)
    out = {
        "n": n,
        "market": market,
        "market_share": counts.max(1) / n,
        "market_variety": (counts > 0).sum(1),
        "market_concentration": ((counts / n[:, None]) ** 2).sum(1),
        "known_user": (frame["user_id"].to_numpy() > 0).astype("i1"),
    }
    for c in np.unique(cat):
        out[f"c{c}"] = counts[:, c] / n
    for f in ("f1", "f2", "f3", "f4", "f5"):
        lst = frame[f].list
        for k, v in [
            ("mean", lst.mean()),
            ("std", lst.std()),
            ("uniq", lst.n_unique() / n),
        ]:
            out[f + "_" + k] = v.to_numpy()
    emb = frame["user_embedding"].to_numpy()
    out["user_norm"] = np.linalg.norm(np.vstack(emb).astype("f4"), axis=1)
    for k in ["event_type", "event_source", "category_id"]:
        h = frame["history__" + k]
        if k == "category_id":
            h = h.list.slice(0, 32)
            fr = (
                pl.DataFrame({"h": h, "market": market})
                .with_row_index("seq")
                .explode("h")
            )
            frac = pl.DataFrame({"seq": np.arange(len(n), dtype="u4")}).join(
                fr.group_by("seq").agg((pl.col("h") == pl.col("market")).mean()),
                on="seq",
                how="left",
                maintain_order="left",
            )["h"]
            out["history_market32"] = frac.to_numpy()
            continue
        out["hist_n"] = h.list.len().to_numpy()
        out["recent_" + k] = h.list.first().to_numpy()
        for d in (
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            if k == "event_type"
            else [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                26,
                28,
            ]
        ):
            out[k + str(d)] = (
                h.list.slice(0, 32)
                .list.eval((pl.element() == d).cast(pl.UInt8))
                .list.mean()
                .to_numpy()
            )
    return (
        pl.DataFrame(out)
        .with_columns(pl.all().cast(pl.Float32))
        .with_columns(pl.col("market", "n").cast(pl.Int32))
    )


def main():
    rng = np.random.default_rng(202611207)
    paths = json.loads(Path("/tmp/avito-position-refit/raw-inventory.json").read_text())
    partial = []
    for i, src in enumerate(sorted(paths)):
        rank = pl.read_parquet(SCORES / f"part-{i:03}.parquet").sort("feed_id")
        needed = [
            "feed_id",
            "user_id",
            "timestamp",
            "category_id",
            "f1",
            "f2",
            "f3",
            "f4",
            "f5",
            "item_id",
            "user_embedding",
            "history__event_type",
            "history__event_source",
            "history__category_id",
        ]
        data = (
            pl.scan_parquet(paths[src])
            .filter(pl.col("feed_id").is_in(rank["feed_id"].implode()))
            .select(needed)
            .collect()
            .sort("feed_id")
        )
        assert data.select("feed_id", "user_id", "timestamp").equals(
            rank.select("feed_id", "user_id", "timestamp")
        )
        features = stats(data)
        n = features["n"].to_numpy()
        idx = np.repeat(np.arange(len(n), dtype="i4"), n)
        offs = np.r_[0, np.cumsum(n)[:-1]]
        p = np.arange(len(idx)) - np.repeat(offs, n)
        v = rank["rank2"].explode().to_numpy().astype(float)
        # Assign randomly chosen *items* to each witness without exposing either within-subset order.
        # Position-indexed IID keys are exchangeable with respect to the observed item order.
        order = np.lexsort((rng.random(len(idx)), idx))
        mask = np.zeros(len(idx), bool)
        mask[order] = p < (n[idx] // 2)
        null = v[np.lexsort((rng.random(len(idx)), idx))]
        for col, x in [("za", v), ("zn_a", null)]:
            features = features.with_columns(
                pl.Series(col, zscore(x, p.astype(float), idx, mask).astype("f4"))
            )
        for col, x in [("zb", v), ("zn_b", null)]:
            features = features.with_columns(
                pl.Series(col, zscore(x, p.astype(float), idx, ~mask).astype("f4"))
            )
        f = pl.concat(
            [data.select("feed_id", "user_id", "timestamp", "item_id"), features],
            how="horizontal",
        )
        partial.append(f)
        if (i + 1) % 16 == 0:
            print("parts", i + 1, flush=True)
    # Some shards omit exceptionally rare categories. Their fractional occupancy is exactly zero.
    tab = pl.concat(partial, how="diagonal_relaxed")
    cats = [c for c in tab.columns if c.startswith("c") and c[1:].isdigit()]
    tab = tab.with_columns(pl.col(cats).fill_null(0))
    src = HERE.parents[1] / "position_permutation" / "per_feed.parquet"
    raw = pl.read_parquet(
        src,
        columns=[
            "feed_id",
            "central80",
            "strong95",
            "rho",
            "observed_pit",
            "random_central80",
            "informative",
        ],
    )
    tab = tab.join(raw, on="feed_id", validate="1:1")
    assert len(tab) == 320058
    tab.write_parquet(WORK / "frame.parquet")
    print("done", tab.shape, flush=True)


if __name__ == "__main__":
    main()
