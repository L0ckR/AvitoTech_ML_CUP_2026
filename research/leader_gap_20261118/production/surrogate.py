"""Matched historical-label lookup control vs terminal-adjusted expected events."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import per_feed_ndcg
from measure import CACHE, CELL_COUNT, KEYS, OUT, RANKS, add_cell, describe, percentile

N_CELLS = CELL_COUNT * 128

def run():
    paths = sorted((CACHE/"train").glob("*.parquet"))
    frows = [np.zeros((300,5),dtype=np.int64) for _ in range(2)]
    fhits = [np.zeros((300,5),dtype=np.int64) for _ in range(2)]
    nfeed = 0
    latest = 0
    for i,path in enumerate(paths):
        f = pl.read_parquet(path,columns=["timestamp","feed_id","pos","target"])
        pos, edge = terminal_indices(f)
        ix = pos*5+edge
        j = i%2
        frows[j] += np.bincount(ix,minlength=1500).reshape(300,5)
        fhits[j] += np.bincount(ix,weights=f["target"],minlength=1500).astype(np.int64).reshape(300,5)
        nfeed += f["feed_id"].n_unique()
        latest = max(latest, f["timestamp"].max())
    rates = []
    for rows,hits in zip(frows,fhits):
        mean = hits.sum()/rows.sum()
        absolute = (hits.sum(axis=1)+50*mean)/(rows.sum(axis=1)+50)
        full = (hits+50*absolute[:,None])/(rows+50)
        rates.append((absolute,full))
    targets = np.zeros(N_CELLS)
    expected = np.zeros((2,N_CELLS))
    obs = np.zeros(N_CELLS,dtype=np.int64)
    for i,path in enumerate(paths):
        f = pl.read_parquet(path,columns=["feed_id","pos","target","category_id",*RANKS])
        ft = cells(f)
        pos,edge = terminal_indices(f)
        a,b = rates[1-i%2]
        obs += np.bincount(ft,minlength=N_CELLS)
        targets += np.bincount(ft,weights=f["target"],minlength=N_CELLS)
        expected[0] += np.bincount(ft,weights=a[pos],minlength=N_CELLS)
        expected[1] += np.bincount(ft,weights=b[pos,edge],minlength=N_CELLS)
    lookup = np.log((targets[None,:]+10)/(expected+10))
    a = pl.read_parquet("solution/history-neural-fulltrain-r02/ensemble-validation.parquet")
    meta = pl.read_parquet(sorted((CACHE/"val").glob("*.parquet")),
                            columns=[*KEYS,"category_id","user_id","timestamp",*RANKS])
    s = a.join(meta,on=KEYS,how="left",validate="1:1").sort("feed_id","item_id")
    assert len(s) == 662210 and not s["timestamp"].null_count() and latest < s["timestamp"].min()
    ft = cells(s)
    s = s.with_columns(pl.Series("absolute",lookup[0,ft]), pl.Series("terminal",lookup[1,ft]),
                       percentile("score").alias("current"))
    for name in ("absolute","terminal"):
        s = s.with_columns((.95*pl.col("current")+.05*percentile(name)).cast(pl.Float32).alias("mix_"+name))
    results = {"shards":len(paths), "historical_folds":[[p.name for p in paths[i::2]] for i in range(2)],
               "historical_feeds":nfeed,"historical_rows":int(obs.sum()),"historical_positives":int(targets.sum()),
               "max_train_timestamp":latest,"min_val_timestamp":s["timestamp"].min(),"coverage":float((obs[ft]>0).mean()),"slices":{}}
    for label, flag in [("tune",True),("late",False)]:
        d = s.filter(pl.col("tuning")==flag)
        info = d.select("feed_id","user_id").unique().sort("feed_id")
        users = info.select(pl.when(pl.col("user_id")>0).then(pl.col("user_id").cast(pl.Int64))
                            .otherwise(-pl.col("feed_id").cast(pl.Int64)-1)).to_series().to_numpy()
        metrics = {}
        for name in ("score","absolute","terminal","mix_absolute","mix_terminal"):
            ids, metrics[name] = per_feed_ndcg(d["feed_id"].to_numpy(),d["target"].to_numpy(),
                                                d[name].to_numpy().astype(np.float32))
            np.testing.assert_array_equal(ids,info["feed_id"].to_numpy())
        results["slices"][label] = {"ndcg":{name:float(v.mean()) for name,v in metrics.items()},
                                    "mix_terminal_minus_mix_absolute":describe(metrics["mix_terminal"]-metrics["mix_absolute"],users),
                                    "mix_absolute_minus_r02":describe(metrics["mix_absolute"]-metrics["score"],users),
                                    "mix_terminal_minus_r02":describe(metrics["mix_terminal"]-metrics["score"],users)}
    (OUT/"surrogate.json").write_text(json.dumps(results,indent=2)+"\n")

def cells(f):
    base = add_cell(f.select(RANKS))["cell"].to_numpy()
    return f["category_id"].to_numpy().astype(np.int32)*CELL_COUNT + base

def terminal_indices(f):
    pos = f["pos"].to_numpy().astype(np.int32)
    assert pos.min() >= 0 and pos.max() < 300
    edge = f.select((pl.col("pos").max().over("feed_id")-pl.col("pos")).clip(0,4)).to_series().to_numpy()
    return pos,edge

if __name__=="__main__":
    run()
