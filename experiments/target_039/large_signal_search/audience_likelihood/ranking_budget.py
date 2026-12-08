"""Measure attainable gain when a selector can only use the fitted, existing full-list orders."""
import json
import numpy as np
import polars as pl

from ..sequential_transducer.context_readout.fit import make_baseline
from ..target_guided_updates.evaluate import FIT_END,TUNE_END,assess,official_scorer
from . import evaluate,separation,slots
from .stage import WORK,HERE


def read(name):
    return json.loads((HERE/(name+".json")).read_text())


def main():
    d,b,old,_=make_baseline()
    f,i,y,t=(d[k] for k in ("f","i","y","t"))
    raw=np.load(WORK/"val.npy",mmap_mode="r")
    x,_,_=evaluate.axes(raw)
    w=np.array(read("frozen")["weights"]["ratio"])
    pred={"submitted":b,"density_ratio":(b.astype("f8")+x["ratio"]@w).astype("f4")}
    raw=np.load(WORK/"separation-val.npy",mmap_mode="r")
    x=separation.axes(raw)
    more=read("separation-frozen")
    params=read("slots")["calibration"]
    cols=pl.scan_parquet("/tmp/avito-model-plan/real_val/impressions/*.parquet").select("feed_id","item_id","category_id").explode("item_id","category_id").sort("feed_id","item_id").collect()
    np.testing.assert_array_equal(f,cols["feed_id"]);np.testing.assert_array_equal(i,cols["item_id"])
    cat=cols["category_id"].to_numpy()
    key=slots.prepare(f,i,cat,b,(raw[:,2]>0)&(raw[:,8]>0)&(cat>0))
    for k in ("repro","simple"):
        direction=x[k]@np.array(more[k])
        pred[k]=(b.astype("f8")+direction).astype("f4")
        pred[k+"_within"]=slots.place(b.astype("f8")+params[k]["scale"]*direction,b,i,key)
    judge=official_scorer()
    out={}
    for name,m in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        per=np.column_stack([assess(z[m],f[m],i[m],y[m],judge)["ndcg"] for z in pred.values()])
        delta=per-per[:,[0]]
        best=delta.max(1)
        out[name]=dict(feeds=len(per),best_fixed_order_delta=float(delta.mean(0).max()),
                       perfect_per_feed_selection_among_these_orders=float(best.mean()),
                       feeds_where_any_helps=int((best>1e-12).sum()),
                       oracle_choose_between_this_and_submitted=np.maximum(delta,0).mean(0).tolist())
    (HERE/"ranking-budget.json").write_text(json.dumps(dict(orders=list(pred),waves=out),indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":main()
