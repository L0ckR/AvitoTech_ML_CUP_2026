"""Transfer audience evidence only between identified alternatives in the same category."""
import json

import numpy as np
import polars as pl

from ..sequential_transducer.context_readout.fit import make_baseline
from ..target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,official_scorer,per_feed_ndcg
from .separation import axes
from .stage import HERE,WORK

GRID=(0,.125,.25,.5,1.,2.)


def prepare(f,i,cat,b,mask):
    eligible=np.flatnonzero(mask)
    g=f[eligible].astype("i8")*256+cat[eligible]
    old=np.lexsort((i[eligible],-b[eligible],g))
    order=eligible[old]
    return eligible,g,order,b[order]


def place(z,b,i,arr):
    eligible,g,order,values=arr
    updated=b.copy()
    ix=np.lexsort((i[eligible],-b[eligible],-z[eligible],g))
    updated[eligible[ix]]=values
    return updated


def main():
    d,b,old,prior=make_baseline()
    f,i,y,t,cal=(d[k] for k in ("f","i","y","t","prior"))
    raw=np.load(WORK/"separation-val.npy",mmap_mode="r")
    x=axes(raw)
    frozen=json.loads((HERE/"separation-frozen.json").read_text())
    cats=(pl.scan_parquet("/tmp/avito-model-plan/real_val/impressions/*.parquet").select("feed_id","item_id","category_id")
          .explode("item_id","category_id").sort("feed_id","item_id").collect())
    np.testing.assert_array_equal(cats["feed_id"],f);np.testing.assert_array_equal(cats["item_id"],i)
    cat=cats["category_id"].to_numpy()
    assert cat.min()>=0 and cat.max()<256
    mask=(raw[:,2]>0)&(raw[:,8]>0)&(cat>0)
    # Fixed support for all methods, independent of the query labels or model weight.
    arr=prepare(f,i,cat,b,mask)
    np.testing.assert_array_equal(place(b,b,i,arr),b)
    pred={};records={}
    for name in ("repro","simple","sham"):
        correction=x[name]@np.array(frozen[name])
        scores=[]
        ca=prepare(f[cal],i[cal],cat[cal],b[cal],mask[cal])
        for w in GRID:
            v=place(b[cal].astype("f8")+w*correction[cal],b[cal],i[cal],ca)
            scores.append(float(per_feed_ndcg(f[cal],y[cal],v)[1].mean()))
        winner=int(np.argmax(scores))
        w=GRID[winner]
        pred[name]=place(b.astype("f8")+w*correction,b,i,arr)
        pred[name+"_fixed"]=place(b.astype("f8")+correction,b,i,arr)
        records[name]=dict(weights=frozen[name],scale=w,calibration_ndcg=scores)
    pred["sham_same"]=place(b.astype("f8")+records["repro"]["scale"]*(x["sham"]@np.array(frozen["repro"])),b,i,arr)
    pred["base"]=b
    # Among the fixed supported slots, sort positives first for a label-informed ceiling.
    pred["oracle"]=place(y.astype("f4"),b,i,arr)
    judge=official_scorer()
    out={}
    for name,m in (("calibration",cal),("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        ff,ii,yy=f[m],i[m],y[m]
        obs={k:assess(z[m],ff,ii,yy,judge) for k,z in pred.items()}
        for initial,new in [(obs["base"],obs["oracle"])]:
            assert (new["ndcg"]>=initial["ndcg"]-1e-12).all()
        res={k:compare(obj,obs["base"],yy) for k,obj in obs.items() if k!="base"}
        res["repro_vs_sham"]=compare(obs["repro"],obs["sham"],yy)
        res["repro_vs_sham_same"]=compare(obs["repro"],obs["sham_same"],yy)
        out[name]=res
    report=dict(grid=GRID,calibration=records,waves=out)
    (HERE/"slots.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:{a:round(z["delta"],7) for a,z in v.items() if a in ("repro","simple","oracle")} for k,v in out.items()},flush=True)


if __name__=="__main__":
    main()
