"""Measure the same-buyer continuation of the ordered model against its signed-placebo update."""
import json
import numpy as np
from ..data import HERE,WORK,SUP
from ..evaluate import real_pairs
from ...organic_choices.evaluate import baselines
from ...cross_category_audience.evaluate import combine
from ...choice_expert.evaluate import FIT_END,TUNE_END
from ...all_shards_boost.evaluate import measure
from ...exact_covisits.recent.release import arrays,apply,HERE as COV
from ...full_list_sampling.evaluate import pairwise

def main():
    root=WORK/"within-buyer"
    frame,fit,_,models,_=baselines()
    f,i,t,y=[frame[k].to_numpy() for k in ("feed_id","item_id","timestamp","target")]
    np.testing.assert_array_equal(np.load(SUP/"val/item.npy"),i)
    keys,old,recent=arrays("val")
    assert keys.cast(frame.select("feed_id","item_id").schema).equals(frame.select("feed_id","item_id"))
    base=apply(models["choice_release"],old,recent,f,json.loads((COV/"submission.json").read_text())["calibration"])
    before=np.load(WORK/"organic-ordered-val.npy")[:,2]
    raw={"start":before,**{k:np.load(root/f"{k}-val.npy") for k in ("real","sham")}}
    items={k:[v] for k,v in raw.items()}
    for k in ("real","sham"):items[k+"_change"]=[raw[k]-before]
    code=np.load(WORK/"val-codes.npy")[np.load(WORK/"val-candidate.npy")]
    scores={};weights={}
    for k,x in items.items(): scores[k],weights[k]=combine(base.astype(float),x,y,fit,f)
    waves=measure(frame,base,scores)
    for w,ok in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        ff,ii,yy=f[ok],i[ok],y[ok]
        for k,alt in (("direct",("real","sham")),("update",("real_change","sham_change"))):
            z=scores[alt[0]][ok]
            waves[w][k+"_vs_sham"]=pairwise(z,scores[alt[1]][ok],ff,ii,yy)
        waves[w]["real_pairs"]=real_pairs(ok,frame,code,base,dict(public=base,**raw))
        print(w,{k:round(v["delta"],7) for k,v in waves[w]["scores"].items()},flush=True)
    (HERE/"within_buyer"/"ranking.json").write_text(json.dumps(dict(waves=waves,weights=weights),indent=2)+"\n")


if __name__=="__main__":main()
