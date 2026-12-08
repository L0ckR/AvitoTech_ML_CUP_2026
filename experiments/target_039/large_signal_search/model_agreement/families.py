"""Standalone rankings and empirical dependence of nearby pair decisions, by period."""
import json
import numpy as np
import polars as pl
from .library import HERE, WORK, DATA, MODELS
from .measure import outcomes, PERIODS

def main():
    t=pl.read_parquet(WORK/"val.parquet")
    p=pl.read_parquet(WORK/"val-pairs.parquet")
    z=np.load(DATA)
    off=z["off"];n=np.diff(off);g=np.searchsorted(off[1:],p["upper_row"],side="right")
    rows={}
    for w in PERIODS:
        fm=z[w];m=np.repeat(fm,n);kp=fm[g]
        local=np.r_[0,np.cumsum(n[fm])]
        scores={};names=[];vote=[]
        for name in ("public",*MODELS):
            x=t[name].to_numpy()[m]
            if not np.isfinite(x).all():continue
            scores[name]=float(outcomes(x,z["y"][m],z["f"][m],z["i"][m],local)[2].mean())
            if name!="public":
                ballot=p[name].to_numpy()[kp]
                assert (ballot>=0).all()
                names.append(name);vote.append(ballot)
        mat=np.array(vote).astype(float)
        rows[w]={"standalone_ndcg":scores,"models":names,"lower_vote_rates":dict(zip(names,mat.mean(1).tolist())),
                 "phi":np.corrcoef(mat).tolist(),"joint_lower_vote_rates":(mat@mat.T/mat.shape[1]).tolist(),
                 "pairs":mat.shape[1]}
    (HERE/"families.json").write_text(json.dumps(rows,indent=2)+"\n")
    for w in ("early","late"):
        q=rows[w];ns=q["models"]
        for a,b in (("catboost","hstu"),("r02","sid_release"),("r02_source","sid_warm")):
            print(w,a,b,q["phi"][ns.index(a)][ns.index(b)])
if __name__=="__main__":main()
