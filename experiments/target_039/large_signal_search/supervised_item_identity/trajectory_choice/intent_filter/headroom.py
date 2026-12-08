"""Maximum observed gain from selecting among frozen complete rankings on each evaluation feed."""
import json

import numpy as np
import polars as pl

from .conditional_transfer import interventions, modifiers
from .fit import ARMS, HERE, ROOT, WORK, archive, axes
from .. import evaluate as trajectory
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END, TUNE_END, assess, components, digest, merge


def run():
    d,b,_,_=make_baseline()
    f,i,y,t=d["f"],d["i"],d["y"],d["t"]
    def read(name): return json_read(HERE/name)
    val=ROOT/"values-val.parquet"
    candidate=pl.read_parquet(val)
    assert np.array_equal(f,candidate["feed_id"]) and np.array_equal(i,candidate["item_id"])
    inputs=trajectory.keyed(val,candidate.select("feed_id","item_id"))
    report=json_read(trajectory.RESULT)
    assert report["score_sha256"]==digest(val)
    coefs=report["calibration"]["arms"]
    signals,_=trajectory.fields(inputs,f,scale=report["calibration"]["common_native_rms"])
    depth=np.load(WORK/"val.npy",mmap_mode="r")
    filt=read("target.json")["weights"]
    cond=read("conditional.json")["coefficients"]
    sizes=archive("val","hlen")[archive("val","ctx")].astype("i4")
    context=modifiers(b,f,sizes)
    forecasts={"base":b}
    for k in ("order_difference","within_real","difference_in_differences","raw_real","rank_real"):
        forecasts[k]=merge(b,signals[k],coefs[k]["weight"])
    for arm in ARMS:
        forecasts["filter_"+arm]=(b.astype("f8")+axes(depth,arm)@filt[arm]).astype("f4")
    for arm,z in interventions(candidate).items():
        forecasts["conditional_"+arm]=(b.astype("f8")+z*(context@cond[arm])).astype("f4")
    groups={
        "primary_only":["order_difference"],
        "trained_real_order":["order_difference","within_real","difference_in_differences","raw_real",
                              "rank_real","filter_real","filter_order_only","conditional_true_order","conditional_difference"],
        "filter_bag_only":["filter_bag"],
        "all_frozen_including_controls":[s for s in forecasts if s!="base"],
    }
    out={}
    for w,m in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        measured={k:assess(v[m],f[m],i[m],y[m])["ndcg"] for k,v in forecasts.items()}
        assert np.isclose(measured["base"].mean(),trajectory.BASE_NDCG[w])
        result={}
        for name,names in groups.items():
            upper=np.maximum.reduce([measured[s] for s in ["base",*names]])-measured["base"]
            result[name]={"delta_with_perfect_choice_of_ranking":float(upper.mean()),
                          "feeds_improvable":int((upper>1e-12).sum()),"feeds":len(upper)}
        out[w]=result
    (HERE/"headroom.json").write_text(json.dumps(dict(groups=groups,waves=out),indent=2)+"\n")
    print(out,flush=True)


def json_read(path):
    return json.loads(path.read_text())


if __name__=="__main__": run()
