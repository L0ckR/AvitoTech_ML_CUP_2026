"""Test hard-choice corrections against matched training on the exact same item slots."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from .sample import HERE,WORK
from ...market.graph import RAW_VAL
from ...choice_expert.evaluate import prepare
from experiments.neural_fulltrain_20261117.compare import per_feed_ndcg
from experiments.target_039.learner.fit import FIT_END,TUNE_END
from experiments.target_039.position_permutation.refit.evaluate import official_scorer


def partition(f,cat,f2):
    # Clipped numeric values can join unrelated entities and remain untouched.
    use=(f2>.015625)&(f2<.984375)
    rows=np.flatnonzero(use)
    order=rows[np.lexsort((f2[rows],cat[rows],f[rows]))]
    change=(np.diff(f[order])!=0)|(np.diff(cat[order])!=0)|(np.diff(f2[order])!=0)
    starts=np.r_[0,np.flatnonzero(change)+1]
    sizes=np.diff(np.r_[starts,len(order)])
    eligible=np.repeat(sizes>=2,sizes)
    return order[eligible],sizes[sizes>=2]


def project(ranks,score,item,idx,n):
    local=np.repeat(np.arange(len(n)),n)
    pos=idx[np.lexsort((item[idx],-ranks[idx],local))]
    chosen=idx[np.lexsort((item[idx],-score[idx],local))]
    out=ranks.copy()
    out[chosen]=ranks[pos]
    return out


def weight(s,anchor,y,fit,idx,n):
    starts=np.r_[0,np.cumsum(n)[:-1]]
    labels=y[idx].astype(float)
    positives=np.add.reduceat(labels,starts)
    allowed=fit[idx[starts]]&(positives>0)&(positives<n)
    sel=idx[np.repeat(allowed,n)]
    sizes=n[allowed]
    st=np.r_[0,np.cumsum(sizes)[:-1]]
    labels=y[sel]/np.repeat(positives[allowed],sizes)
    x=s[sel].astype(float)
    scale=x.std().clip(.01)
    x=np.column_stack((anchor[sel],x/scale))
    def loss(w):
        z=x@w
        e=np.exp(z-np.repeat(np.maximum.reduceat(z,st),sizes))
        p=e/np.repeat(np.add.reduceat(e,st),sizes)
        return -labels@np.log(p.clip(1e-99))/len(st)+.015*w[1]**2, x.T@(p-labels)/len(st)+[0.,.03*w[1]]
    opt=minimize(loss,[1.,0.],jac=True,method="L-BFGS-B",bounds=[(.1,5.),(-3.,3.)])
    assert opt.success
    return anchor*opt.x[0]+s*opt.x[1]/scale,{"groups":len(st),"coefficient":float(opt.x[1]/scale),"anchor":float(opt.x[0])}


def main():
    raw,fit,ranks,anchor=prepare()
    f,item,y,t=(raw[k].to_numpy() for k in ("feed_id","item_id","target","timestamp"))
    features=(pl.read_parquet(str(RAW_VAL/"impressions/*.parquet"),columns=["feed_id","item_id","category_id","f2"])
              .explode("item_id","category_id","f2").sort("feed_id","item_id"))
    assert raw.select("feed_id","item_id").equals(features.select("feed_id","item_id"))
    ix,n=partition(f,features["category_id"].to_numpy(),features["f2"].to_numpy())
    pred=pl.read_parquet(WORK/"predictions.parquet")
    assert raw.select("feed_id","item_id").equals(pred.select("feed_id","item_id"))
    scores={"incumbent":ranks}
    calibration={}
    for k in ("hard","matched"):
        difference=(pred[k]-pred["base"]).to_numpy()
        score,calibration[k]=weight(difference,anchor,y,fit,ix,n)
        scores[k]=project(ranks,score,item,ix,n)
    scores["oracle"]=project(ranks,y.astype(float)*1000+ranks,item,ix,n)
    official=official_scorer()
    report={"calibration":calibration}
    for name,hold in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        nd={k:per_feed_ndcg(f[hold],y[hold],v[hold])[1] for k,v in scores.items()}
        for k in ("hard","matched"):
            o=official(pl.DataFrame({"feed_id":f[hold],"target":y[hold],"score":scores[k][hold]}))
            np.testing.assert_allclose(o["ndcg"],nd[k].mean(),atol=1e-12,rtol=0)
        d=nd["hard"]-nd["incumbent"]
        report[name]={"feeds":len(d),"ndcg":{k:float(v.mean()) for k,v in nd.items()},
                      "delta":{k:float((v-nd["incumbent"]).mean()) for k,v in nd.items()},
                      "hard_minus_matched":float((nd["hard"]-nd["matched"]).mean()),
                      "helped":int((d>1e-12).sum()),"hurt":int((d< -1e-12).sum())}
    (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
