"""Evaluate prespecified label-free historical position summaries. Run from project root."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import per_feed_ndcg

OUT = Path(__file__).parent
CACHE = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features")
FLOAT_RANKS = [f"f{i}_feed_rank" for i in range(1, 6)]
RANKS = [*FLOAT_RANKS, "embedding_cosine_feed_rank"]
KEYS = ["feed_id", "item_id"]
CELL_COUNT = 3 ** len(RANKS)

def describe(delta, users):
    if not len(delta):
        return {"feeds": 0}
    _, ix = np.unique(users, return_inverse=True)
    n = np.bincount(ix)
    total = np.bincount(ix, weights=delta)
    rng = np.random.default_rng(6718)
    samples = []
    for _ in range(5000):
        draw = rng.integers(0, len(n), len(n))
        samples.append(total[draw].sum() / n[draw].sum())
    return {"mean": np.mean(delta).item(), "feeds": len(delta), "users": len(n),
            "ci95": np.quantile(samples, [.025, .975]).tolist(),
            "ci975": np.quantile(samples, [.0125, .9875]).tolist()}

def percentile(name):
    return pl.col(name).rank("average").over("feed_id") / pl.len().over("feed_id")

def add_cell(d):
    bins = [((pl.col(name) * 3).floor().clip(0, 2).fill_nan(1).fill_null(1).cast(pl.Int32) * 3**i)
            for i, name in enumerate(RANKS)]
    return d.with_columns(pl.sum_horizontal(bins).alias("cell"))

def production(path):
    cols = ["feed_id", "item_id", "timestamp", "pos", *RANKS]
    d = pl.read_parquet(path, columns=cols)
    return add_cell(d).with_columns(
        (1 - (pl.col("pos").rank("average").over("feed_id") - .5) / pl.len().over("feed_id")).alias("front")
    )

def feed_corr(d, x, y):
    ranks = d.select("feed_id", percentile(x).alias("x"), percentile(y).alias("y"))
    rho = ranks.group_by("feed_id").agg(pl.corr("x", "y").alias("r"))["r"].to_numpy()
    good = np.isfinite(rho)
    return {"mean": np.mean(rho[good]).item(), "eligible": int(good.sum())}

def transfer():
    p = sorted((CACHE / "train").glob("*.parquet"))[:16]
    sums = np.zeros(CELL_COUNT)
    counts = np.zeros(CELL_COUNT, dtype=np.int64)
    train_feeds = 0
    latest_prod = 0
    for path in p[:-2]:
        f = production(path)
        cell = f["cell"].to_numpy()
        sums += np.bincount(cell, weights=f["front"].to_numpy(), minlength=CELL_COUNT)
        counts += np.bincount(cell, minlength=CELL_COUNT)
        train_feeds += f["feed_id"].n_unique()
        latest_prod = max(latest_prod, f["timestamp"].max())
    lookup = (sums + 16) / (counts + 32)
    a = pl.read_parquet("solution/history-neural-fulltrain-r02/ensemble-validation.parquet")
    meta = pl.read_parquet(sorted((CACHE / "val").glob("*.parquet")), columns=[*KEYS, "timestamp", "user_id", *RANKS])
    a = a.join(meta, on=KEYS, how="left", validate="1:1")
    assert len(a) == 662210 and not a["timestamp"].null_count() and latest_prod < a["timestamp"].min()
    a = add_cell(a).with_columns(pl.Series("proxy_a", lookup[add_cell(a)["cell"].to_numpy()]))
    val_items = a.select("item_id").unique()
    summaries = []
    for path in p[:-2]:
        f = production(path).join(val_items, on="item_id", how="semi")
        f = f.with_columns((pl.col("front") - lookup[f["cell"].to_numpy()]).alias("resid"))
        summaries.append(f.group_by("item_id").agg(pl.col("resid").sum().alias("total"), pl.len().alias("n")))
    item = pl.concat(summaries).group_by("item_id").agg(pl.col("total", "n").sum())
    a = a.join(item, on="item_id", how="left", validate="m:1").with_columns(
        (pl.col("total") / (pl.col("n") + 5)).fill_null(0).alias("proxy_b"),
        percentile("score").alias("current"), percentile("proxy_a").alias("ra"))
    a = a.with_columns((.9*pl.col("current") + .1*pl.col("ra")).alias("blend_a"),
                       (pl.col("current") + .1*pl.col("proxy_b")).alias("blend_b")).sort("feed_id", "item_id")
    checks = []
    for path in p[-2:]:
        f = production(path)
        f = f.with_columns(pl.Series("proxy_a", lookup[f["cell"].to_numpy()]))
        checks.append({"shard": path.name, "rows": len(f), "rank_rho_proxy_a_front": feed_corr(f,"proxy_a","front")})
    out = {"label_free_train_shards":[path.name for path in p[:-2]], "lookup_feeds":train_feeds,
           "lookup_rows":int(counts.sum()), "max_train_timestamp":latest_prod, "min_val_timestamp":a["timestamp"].min(),
           "heldout_production":checks, "item_coverage":a["n"].is_not_null().mean(), "slices":{}}
    for tuning, label in [(True, "tune"), (False, "late")]:
        s = a.filter(pl.col("tuning") == tuning)
        labels = s["target"].to_numpy()
        feed = s["feed_id"].to_numpy()
        meta = s.select("feed_id","user_id").unique().sort("feed_id")
        # Anonymous id 0 means missing user; handle those feeds as separate clusters.
        users = meta.select(pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
                            .otherwise(-pl.col("feed_id").cast(pl.Int64) - 1)).to_series().to_numpy()
        ids, base = per_feed_ndcg(feed, labels, s["score"].to_numpy())
        np.testing.assert_array_equal(ids, meta["feed_id"].to_numpy())
        results = {"base_ndcg": float(base.mean()), "rank_rho_current_proxy_a": feed_corr(s, "score", "proxy_a"),
                   "rank_rho_current_proxy_b":feed_corr(s, "score", "proxy_b")}
        for feature in ("proxy_a", "proxy_b", "blend_a", "blend_b"):
            _, new = per_feed_ndcg(feed, labels, s[feature].to_numpy().astype(np.float32))
            results[feature] = {"ndcg":new.mean().item(), "change":describe(new-base, users)}
        out["slices"][label] = results
    (OUT/"transfer.json").write_text(json.dumps(out, indent=2)+"\n")

def residual():
    frame = pl.read_parquet("/tmp/avito-gap-prodscores.parquet").with_columns(
        percentile("history_cosine_max").alias("h"), percentile("nn").alias("nr"))
    medians = frame.with_columns(((pl.col("pos") + 1).cast(pl.Float64).log(2).floor().cast(pl.Int16)).alias("bucket")).group_by("bucket").agg(
        pl.len().alias("rows"), pl.col("target").mean().alias("engagement"),
        pl.col("pos").min().alias("min_pos"),pl.col("pos").max().alias("max_pos")).sort("bucket")
    metrics = {"all":[], "nn":[], "nn_plus_observables":[]}
    pairs = {a:0 for a in metrics}
    for d in frame.partition_by("feed_id"):
        positives = d["target"].to_numpy() == 1
        if not positives.any() or positives.all():
            continue
        pos = d["pos"].to_numpy()
        early = pos[positives,None] < pos[~positives][None,:]
        nn = d["nr"].to_numpy()
        near = np.abs(nn[positives,None]-nn[~positives][None,:]) <= .05
        features = d.select(*RANKS, "h").to_numpy()
        close = np.max(np.abs(features[positives,None,:] - features[~positives][None,:,:]),axis=2) <= .2
        feed_id = d["feed_id"][0]
        user = d["user_id"][0]
        cluster = user if user > 0 else -feed_id-1
        for name, mask in [("all", np.ones_like(early)),("nn",near),("nn_plus_observables",near&close)]:
            if mask.any():
                pairs[name] += mask.sum().item()
                metrics[name].append((early[mask].mean(),cluster))
    report = {"feeds":frame["feed_id"].n_unique(), "rows":len(frame), "positives":frame["target"].sum(),
              "response_by_position":medians.to_dicts(),
              "r02_rank_vs_pos_spearman":feed_corr(frame,"nn","pos"),"within_feed_positive_earlier":{}}
    for name, data in metrics.items():
        arr = np.asarray(data)
        report["within_feed_positive_earlier"][name] = {**describe(arr[:,0],arr[:,1]),"pairs":pairs[name]}
    (OUT/"production.json").write_text(json.dumps(report, indent=2)+"\n")

if __name__ == "__main__":
    import sys
    {"transfer":transfer, "residual":residual}[sys.argv[1]]()
