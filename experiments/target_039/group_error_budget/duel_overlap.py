"""Measure historical head-to-head support for the alternative first few groups on fit."""
import itertools
import json
from pathlib import Path
import numpy as np
import polars as pl

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-group-error-budget")


def measure():
    pairs=pl.read_parquet(WORK/"production_group_pairs.parquet")
    levels={(a,b):(n,both) for a,b,n,both in
            pairs.select("group_a","group_b","source_users","both_winners_different_users").iter_rows()}
    fit=(pl.scan_parquet(WORK/"groups.parquet").filter(pl.col("wave")==0)
         .group_by("feed_id","group_key").agg(pl.col("rank").min()).sort("feed_id","rank").collect())
    ids,starts,lengths=np.unique(fit["feed_id"],return_index=True,return_counts=True)
    if len(ids)!=7533: raise ValueError("Wrong split")
    nodes=fit["group_key"].to_numpy()
    counts=np.zeros((len(ids),2,3),np.int32)
    for ix,(a,n) in enumerate(zip(starts,lengths,strict=True)):
        top=nodes[a:a+min(n,5)]
        for i,j in itertools.combinations(range(len(top)),2):
            key=tuple(sorted((int(top[i]),int(top[j]))))
            users,both=levels.get(key,(0,False))
            status=np.array([1,users>=2,both])
            counts[ix,0]+=status
            if i==0:
                counts[ix,1]+=status
    ret={}
    for j,k in enumerate(("any_two_of_first_five","leading_group_vs_other_four")):
        ret[k]={name:{"feed_count":int(np.count_nonzero(d)), "feed_fraction":float((d>0).mean()),"pair_instances":int(d.sum())}
                for name,d in zip(["all_candidates","at_least_two_historical_users","both_winners_distinct_historical_users"],counts[:,j].T)}
    print(ret,flush=True)
    (HERE/"duel_overlap.json").write_text(json.dumps(ret,indent=2)+"\n")


if __name__=="__main__":
    measure()
