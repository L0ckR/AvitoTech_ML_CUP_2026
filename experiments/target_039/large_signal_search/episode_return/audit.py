"""Independent reconstruction from the raw lists on a random buyer sample."""
import json
from collections import Counter
import numpy as np
import polars as pl
from ..organic_choices.data import CUT, H
from .train import HERE, WORK, PAST, BOOK, VAL, TRAIN, FUTURE, WINDOW, embeddings


def main():
    rows=pl.read_parquet(WORK/"source.parquet")
    src=pl.read_parquet(PAST,columns=["user_id","timestamp","feed_id",*H])
    vu=pl.read_parquet(str(VAL/"impressions/*.parquet"),columns=["user_id"])["user_id"]
    assert src["user_id"].min()>0 and src["user_id"].n_unique()==len(src) and not np.intersect1d(src["user_id"],vu).size
    elig=rows["feed_id"].unique().sort()
    ids=np.random.default_rng(61833).choice(elig.to_numpy(),320,replace=False)
    source=src.filter(pl.col("feed_id").is_in(pl.Series(ids).implode()))
    reference=rows.filter(pl.col("feed_id").is_in(pl.Series(ids).implode()))
    lookup={(r["feed_id"],r["node"]):r for r in reference.iter_rows(named=True)}
    centers=np.load(BOOK)["first"].astype(float)
    vec=embeddings(TRAIN)
    n=Counter()
    for r in source.iter_rows(named=True):
        records=list(zip(*[r[k] for k in H]))
        ids,idx,cat,kind,origin=tuple(map(np.asarray,zip(*records[:(WINDOW+FUTURE)])))
        valid=(idx>=0)&(cat>=0)&(cat<54)&(ids>0)
        v=vec[idx[valid]].astype(float)
        norm=np.linalg.norm(v,axis=1);v=v/np.maximum(norm[:,None],1e-12)
        sid=np.argmin((centers**2).sum(1)[None,:]-2*v@centers.T,axis=1)
        node=np.full(len(ids),-1,int)
        node[valid]=np.where(norm>0,cat[valid].astype(int)*64+sid,-1)
        past=set(ids[FUTURE:])
        future=[]; chosen=set()
        for j in range(FUTURE-1,-1,-1):
            if node[j]>=0 and ids[j] not in past and ids[j] not in chosen:
                future.append(node[j]);chosen.add(ids[j])
            if len(future)==8:break
        assert len(future)==8
        for t in sorted(set(node[FUTURE:])-{-1}):
            age=np.flatnonzero(node[FUTURE:]==t);pos=age+FUTURE
            q=lookup[(r["feed_id"],t)]
            assert q["label"]==(t in future) and q["last_age"]==age[0] and q["n"]==len(age)
            last=pos[0];older=[p for p in pos[1:] if ids[p]==ids[last]]
            assert q["last_again"]==bool(older)
            assert q["last_type_change"]==bool(older and kind[last]!=kind[older[0]])
            assert q["last_source_change"]==bool(older and origin[last]!=origin[older[0]])
            cut=np.flatnonzero(np.diff(age)>1)
            assert q["run"]==(cut[0]+1 if len(cut) else len(age))
            n["topic_rows"]+=1;n["positive"]+=bool(q["label"]);n["recent_repeats"]+=bool(older)
        n["buyers"]+=1
    assert n["topic_rows"]==len(lookup)
    assert src.filter(pl.col("timestamp")<CUT)["timestamp"].max()<src.filter(pl.col("timestamp")>=CUT)["timestamp"].min()
    result=dict(n);result.update(source_buyers=len(src),users_overlap_official=0,
                                  held_shares_fit_buyers=False,using_one_snapshot_per_buyer=True)
    (HERE/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
