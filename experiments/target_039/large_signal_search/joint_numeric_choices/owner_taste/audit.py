"""Independently recover sampled training choices and numerical inputs from raw parquet."""
import json
import numpy as np
import polars as pl
from ...sequential_transducer.stage import inventory
from .stage import CACHE, HERE, ROOT, CUT, SEED, load


def main():
    f,uid,t,x,y,usr=(load(CACHE,k) for k in ("feed","uid","time","candidates","label","user"))
    order=np.argsort(f)
    assert len(np.unique(uid))==len(y) and len(np.unique(f))==len(f)
    held=t>=CUT
    assert t[~held].max()<t[held].min()
    verified=0
    amb=0
    checked_ids=[]
    samples=np.random.default_rng(SEED+71)
    files=inventory("train")
    for p in (0,39,77,154,238,503):
        af=load(ROOT/"train"/f"{p:03}","feed")
        common=np.intersect1d(af,f)
        ids=samples.choice(common,18,replace=False)
        cols=["feed_id","user_id","timestamp","user_embedding","target","pos",*[f"f{j}" for j in range(1,6)]]
        rows=pl.scan_parquet(files[p]).filter(pl.col("feed_id").is_in(ids.tolist())).select(cols).collect()
        assert len(rows)==len(ids)
        for row in rows.iter_rows(named=True):
            feed=row["feed_id"]
            i=order[np.searchsorted(f[order],feed)]
            assert (f[i],uid[i],t[i])==(feed,row["user_id"],row["timestamp"])
            np.testing.assert_array_equal(usr[i],row["user_embedding"])
            raw=np.stack([row[f"f{j}"] for j in range(1,6)],axis=1).astype("f4")
            pos=np.asarray(row["pos"])
            labels=np.asarray(row["target"])
            rank=(1+(raw[None,:,:]<raw[:,None,:]).sum(axis=1)+.5*((raw[None,:,:]==raw[:,None,:]).sum(axis=1)-1))/len(raw)
            a=np.argsort(pos)
            options=[]
            for start in range(len(raw)-2):
                group=a[start:start+3]
                if not np.all(np.diff(pos[group])==1):
                    continue
                if not np.array_equal(raw[group],x[i,:,:5]):
                    continue
                if not np.allclose(rank[group],x[i,:,5:],rtol=0,atol=3e-8):
                    continue
                options.append(group)
            assert any(labels[g].sum()==1 and np.argmax(labels[g])==y[i] for g in options)
            amb+=int(len(options)>1)
            verified+=1
            checked_ids.append(int(feed))
    report=dict(raw_files=6,independent_source_triplets=verified,ambiguous_exact_numeric_matches=amb,
                unique_buyers=len(np.unique(uid)),training_max_time=int(t[~held].max()),held_min_time=int(t[held].min()),
                checks=["published buyer vector","before-show raw features and own-slate midranks","display positions consecutive","exactly one positive at saved index"],checked_feed_ids=checked_ids)
    (HERE/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(verified,amb)


if __name__=="__main__":
    main()
