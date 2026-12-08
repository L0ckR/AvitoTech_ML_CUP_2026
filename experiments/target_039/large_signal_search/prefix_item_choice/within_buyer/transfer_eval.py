import json
import numpy as np

from ..data import HERE,WORK,SUP
from ..evaluate import real_pairs,PRIOR
from ...organic_choices.evaluate import baselines
from ...cross_category_audience.evaluate import combine
from ...choice_expert.evaluate import FIT_END,TUNE_END,ranked_metrics
from ...all_shards_boost.evaluate import measure
from ...exact_covisits.recent.release import arrays,apply,HERE as COV
from ...full_list_sampling.evaluate import pairwise


def main():
    frame,fit,_,models,_=baselines()
    f,i,t,y=[frame[k].to_numpy() for k in ("feed_id","item_id","timestamp","target")]
    np.testing.assert_array_equal(i,np.load(SUP/"val/item.npy"))
    keys,old,recent=arrays("val")
    assert keys.cast(frame.select("feed_id","item_id").schema).equals(frame.select("feed_id","item_id"))
    base=apply(models["choice_release"],old,recent,f,json.loads((COV/"submission.json").read_text())["calibration"])
    with np.load(PRIOR/"prep.npz") as p:
        assert np.array_equal(f,p["f"]) and np.array_equal(i,p["i"])
        check=p["b"];prior=p["prior"]
    codes=np.load(WORK/"val-codes.npy")[np.load(WORK/"val-candidate.npy")]
    report={}
    for phase in ("choice","adapt"):
        native={tag:np.load(WORK/f"{phase}-{arm}-val.npy")[:,0] for tag,arm in
                    (("original","ordered"),("real","own-real"),("sham","own-sham"))}
        pieces={k:[v] for k,v in native.items()}
        for label in ("real","sham"):pieces[label+"_relative"]=[native[label]-native["original"]]
        cal=fit if phase=="choice" else prior;anchor=base if phase=="choice" else check
        scores={};weights={}
        for k,values in pieces.items():
            scores[k],weights[k]=combine(anchor.astype(float),values,y,cal,f)
        waves=measure(frame,base,scores)
        for w,ok in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
            ff,ii,yy=f[ok],i[ok],y[ok]
            waves[w]["native"]={k:float(ranked_metrics(v[ok],ff,ii,yy)[0].mean()) for k,v in native.items()}
            waves[w]["real_vs"]={k:pairwise(scores["real"][ok],v[ok],ff,ii,yy) for k,v in
                                (("public",base),("original",scores["original"]),("sham",scores["sham"]))}
            waves[w]["within_code"]=real_pairs(ok,frame,codes,base,dict(public=base,**native))["fine"]
            print(phase,w,{k:round(v["delta"],6) for k,v in waves[w]["scores"].items()},flush=True)
        report[phase]=dict(weights=weights,waves=waves)
    (HERE/"within_buyer"/"transfer-results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
