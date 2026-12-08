"""Compare book-matched future choices with actual labeled choices on the same slates."""
import json
import numpy as np
import polars as pl

from .data import HERE, WORK, SUP
from ..cross_category_audience.evaluate import combine
from ..choice_expert.evaluate import components, FIT_END, TUNE_END, ranked_metrics, official_scorer
from ..full_list_sampling.evaluate import pairwise
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import arrays,apply,HERE as COV
from ..paired_response_transfer.audit.check import CACHE as PRIOR
from ..all_shards_boost.evaluate import measure

ARMS=("ordered","shuffled","scratch")


def real_pairs(mask, frame, code, base, scorers):
    f,item,y=[frame[k].to_numpy()[mask] for k in ("feed_id","item_id","target")]
    code=code[mask]
    category=np.load(SUP/"val/cat.npy")[mask]
    b=base[mask]
    scores=np.stack([s[mask] for s in scorers.values()],axis=-1)
    totals={k:np.zeros(scores.shape[1]) for k in ("fine","near_fine","coarse","all")}
    feed_count=dict.fromkeys(totals,0);pairs=dict.fromkeys(totals,0)
    starts,sizes=components(f)
    for a,n in zip(starts,sizes):
        ix=np.arange(a,a+n)
        left=np.flatnonzero(y[ix]>0)+a;right=np.flatnonzero(y[ix]==0)+a
        if not len(left) or not len(right):continue
        ok=item[left,None]!=item[right]
        match=(category[left,None]==category[right])&(code[left,None]>0)&(code[right]>0)
        fine=match&(code[left,None]==code[right]);coarse=match&((code[left,None]-1)//64==(code[right]-1)//64)
        close=np.abs(b[left,None]-b[right])<=.25
        d=scores[left,None,:]-scores[right][None,:,:]
        hit=(d>0)+.5*(d==0)
        for name,m in (("fine",fine),("near_fine",fine&close),("coarse",coarse),("all",ok)):
            use=m&ok
            if use.any():
                totals[name]+=hit[use].mean(0);feed_count[name]+=1;pairs[name]+=int(use.sum())
    return {k:dict(feeds=feed_count[k],pairs=pairs[k],accuracy=dict(zip(scorers,(totals[k]/max(1,feed_count[k])).tolist()))) for k in totals}


def main():
    d,fit,_,arch,_=baselines()
    f,i,t,y=[d[k].to_numpy() for k in ("feed_id","item_id","timestamp","target")]
    keys,old,new=arrays("val")
    assert keys.cast(d.select("feed_id","item_id").schema).equals(d.select("feed_id","item_id"))
    np.testing.assert_array_equal(i,np.load(SUP/"val/item.npy"))
    np.testing.assert_array_equal(y,np.load(SUP/"val/target.npy"))
    np.testing.assert_array_equal(f,np.repeat(np.load(SUP/"val/feed.npy"),np.load(SUP/"val/size.npy")))
    base=apply(arch["choice_release"],old,new,f,json.loads((COV/"submission.json").read_text())["calibration"])
    with np.load(PRIOR/"prep.npz") as saved:
        assert np.array_equal(saved["i"],i) and np.array_equal(saved["f"],f)
        prior=saved["prior"];protected=saved["b"]
    assert prior.sum() and np.array_equal(protected[t>FIT_END],base[t>FIT_END])
    codes=np.load(WORK/"val-codes.npy")[np.load(WORK/"val-candidate.npy")]
    output={};judge=official_scorer()
    for phase,column in (("organic",2),("choice",0),("adapt",0)):
        arms=ARMS[:2] if phase=="organic" else ARMS
        pred={k:np.load(WORK/f"{phase}-{k}-val.npy") for k in arms}
        raw={k:v[:,column] for k,v in pred.items()}
        primary={k:[v] for k,v in raw.items()}
        primary["ordered_minus_shuffled"]=[raw["ordered"]-raw["shuffled"]]
        if phase!="organic":
            for k in arms:
                primary[k+"_personal"]=[pred[k][:,1]]
            primary["ordered_minus_scratch"]=[raw["ordered"]-raw["scratch"]]
        merged={};weights={}
        cal=prior if phase=="adapt" else fit
        anchor=protected if phase=="adapt" else base
        for name,values in primary.items():
            merged[name],weights[name]=combine(anchor.astype(float),values,y,cal,f)
        waves=measure(d,base,merged)
        for name,mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
            ff,ii,yy=f[mask],i[mask],y[mask]
            w=waves[name];w["native"]={}
            for k,score in raw.items():
                v=score[mask].astype("f4")
                metrics=ranked_metrics(v,ff,ii,yy)[0]
                official=judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=v)))["ndcg"]
                assert abs(official-metrics.mean())<1e-12
                w["native"][k]=float(official)
            w["merged_comparisons"]={k:pairwise(merged["ordered"][mask],v[mask],ff,ii,yy)
                                     for k,v in {**{p:merged[p] for p in arms if p!="ordered"},"public":base}.items()}
            w["pairs"]=real_pairs(mask,d,codes,base,dict(public=base,**raw))
            print(phase,name,w["native"],w["scores"]["ordered"]["delta"],flush=True)
        output[phase]=dict(calibration=weights,waves=waves)
    (HERE/"results.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":main()
