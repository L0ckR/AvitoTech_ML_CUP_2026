"""How much discriminatory opportunity survives exact-length and within-slate permutation?"""
import json
import numpy as np
import polars as pl
from .library import WORK,DATA,HERE

def main():
    t=pl.read_parquet(WORK/"val-pairs.parquet")
    d=np.load(DATA)
    off=d["off"];n=np.diff(off); f=d["f"];y=d["y"].astype(int)
    a=t["upper_row"].to_numpy();b=t["lower_row"].to_numpy();g=np.searchsorted(off[1:],a,side="right")
    dc=1/np.log2(np.arange(n.max())+2.)
    ideal=np.r_[0,dc.cumsum()][np.add.reduceat(y,off[:-1])]
    rank=t["r1"].to_numpy()
    gain=(y[b]-y[a])*(dc[rank-1]-dc[t["r2"].to_numpy()-1])/ideal[g]
    cut=json.loads((HERE/"results.json").read_text())["margin_cuts"]
    base=[t[k].to_numpy() for k in ("cat","size_bin","rank_bin","gap_bin")]+[np.digitize(t["margin"],cut)]
    rows={}
    for w in ("fit","cal","early","late"):
        mask=d[w][g];nf=int(d[w].sum());rows[w]={}
        v=gain[mask];hi=rank[mask];usable=(t["catboost"].to_numpy()[mask]==1)&(t["hstu"].to_numpy()[mask]==1)
        for label,extra in (("coarse",[]),("exact_length",[n[g]]),("same_feed",[g])):
            _,z=np.unique(np.column_stack(base+extra)[mask],axis=0,return_inverse=True)
            count=np.bincount(z);sel=np.bincount(z[usable],minlength=len(count))
            locked=sel[z]==count[z];prob=sel[z]/count[z]
            order=np.lexsort((-v,z));starts=np.r_[0,np.flatnonzero(np.diff(z[order]))+1]
            keep=(np.arange(len(v))-np.repeat(starts,count))<np.repeat(sel,count)
            absolute_delta=v[order][keep].sum()/nf
            expected_delta=(v*prob).sum()/nf
            def summary(p):
                return {"selected":int(np.sum(usable&p)),"forced":int(np.sum(usable&p&locked)),
                        "decisive_selected":int(np.sum(usable&p&(v!=0))),
                        "decisive_forced":int(np.sum(usable&p&locked&(v!=0)))}
            rows[w][label]={"best_permutation_minus_mean":float(absolute_delta-expected_delta),
                       "observed_minus_mean":float(v[usable].sum()/nf-expected_delta),
                       "overall":summary(np.ones(len(hi),bool)),"upper_top2":summary(hi<=2),
                       "upper_top10":summary(hi<=10)}
    (HERE/"support.json").write_text(json.dumps(rows,indent=2)+"\n")
    print({k:[r["same_feed"]["upper_top2"],r["exact_length"]["upper_top2"]] for k,r in rows.items()})
if __name__=="__main__":main()
