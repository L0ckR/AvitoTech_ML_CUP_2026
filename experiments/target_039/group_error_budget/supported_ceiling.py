"""Fit-period opportunity with one historically supported pair of groups per list."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.group_error_budget.inputs import CANDIDATES, DEFAULT, HERE, KEYS
from experiments.target_039.group_error_budget.oracle_exact import best_group_dcg

BANK = Path("/tmp/avito-group-error-budget/production_group_pairs.parquet")


def main():
    bank = pl.read_parquet(BANK).filter(pl.col("source_users")>=2)
    support = {(a,b):bool(both) for a,b,both in bank.select(
        "group_a","group_b","both_winners_different_users").iter_rows()}
    group = pl.scan_parquet(DEFAULT).filter(pl.col("wave")==0).collect()
    targets = pl.scan_parquet(CANDIDATES).filter(pl.col("wave")==0).select(*KEYS,"target").collect()
    frame = group.join(targets,on=KEYS,how="left",validate="1:1").sort("feed_id","rank")
    if frame["target"].null_count() or len(frame)!=len(targets) or set(frame["target"])!={0,1}:
        raise ValueError("Invalid fit-only join")
    feeds,starts,sizes = np.unique(frame["feed_id"],return_index=True,return_counts=True)
    nodes,y = frame["group_key"].to_numpy(),frame["target"].to_numpy().astype(int)
    best = np.zeros((len(feeds),2))
    edges = np.zeros((len(feeds),2),int)
    for i,(start,size) in enumerate(zip(starts,sizes,strict=True)):
        g = nodes[start:start+size]
        labels = y[start:start+size]
        d = 1/np.log2(np.arange(size)+2)
        ideal = d[:labels.sum()].sum()
        _,first = np.unique(g,return_index=True)
        for a,b in combinations(g[np.sort(first)[:5]],2):
            key = (int(min(a,b)),int(max(a,b)))
            if key not in support:
                continue
            n = 2 if support[key] else 1
            edges[i,:n] += 1
            take = (g==a)|(g==b)
            if labels[take].any():
                exact = best_group_dcg(g[take],labels[take],d[take])
                gain = (exact - labels[take] @ d[take]) / ideal
                best[i,:n] = np.maximum(best[i,:n], gain)
    report = {"feeds":len(feeds),"bank_sha256":digest(BANK),"group_sha256":digest(DEFAULT),
              "action":"Select at most one pair among the first five distinct r02 groups. Reassign only "
                       "their own slots while preserving both within-group orders. Other positions stay fixed.",
              "fit":{name:{"feeds_with_supported_pair":int((edges[:,i]>0).sum()),
                           "supported_feed_pairs":int(edges[:,i].sum()),
                           "feeds_with_possible_gain":int((best[:,i]>1e-12).sum()),
                           "oracle_delta_per_all_feeds":float(best[:,i].mean())}
                     for i,name in enumerate(["at_least_two_production_users","both_outcomes_on_different_users"])}}
    (HERE/"supported_ceiling.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["fit"]),flush=True)


if __name__=="__main__":
    main()
