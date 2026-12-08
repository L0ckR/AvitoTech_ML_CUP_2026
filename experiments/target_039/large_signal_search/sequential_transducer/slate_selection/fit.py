"""A single pre-registered whole-slate selector and a length-matched shuffled-outcome control."""

import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.special import softmax

from ...exact_covisits.recent.evaluate import arrays
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,digest,official_scorer,per_feed_ndcg,sup
from ..evaluate import KEYS,PRED,scores

HERE=Path(__file__).resolve().parent
RIDGE=.03
THRESHOLDS=(None,.02,.01,0.)
FEATURES=(
    "log_length","entropy_hstu_minus_base","log_ratio_score_dispersion",
    "hstu_top_two_margin","base_top_two_margin","hstu_first_fifth_margin","base_first_fifth_margin",
    "same_top","top10_fraction_in_common","any_witness_at_hstu_top_minus_base_top",
    "both_witnesses_at_hstu_top_minus_base_top","top10_witness_coverage_hstu_minus_base",
)


def build_features(base,candidate,feed,item,witness,both):
    start,sizes=components(feed)
    x=np.empty((len(start),len(FEATURES)),"f8")
    for j,(a,n) in enumerate(zip(start,sizes)):
        sl=slice(a,a+n); ii=item[sl]
        obs=witness[sl]; repeat=both[sl]
        def ranked(values):
            z=values[sl].astype("f8")
            rank=np.lexsort((ii,-z))
            sd=z.std()
            centered=(z-z.mean())/max(sd,1e-9)
            p=softmax(centered)
            entropy=-(p*np.log(p.clip(1e-300))).sum()/np.log(n)
            return rank,sd,centered[rank[0]]-centered[rank[1]],centered[rank[0]]-centered[rank[4]],entropy
        bh,bb,b12,b15,be=ranked(base)
        mh,mm,m12,m15,me=ranked(candidate)
        k=min(10,n)
        x[j]=[np.log(n),me-be,np.log(max(mm,1e-9)/max(bb,1e-9)),m12,b12,m15,b15,
              int(bh[0]==mh[0]),np.intersect1d(mh[:k],bh[:k]).size/k,
              int(obs[mh[0]])-int(obs[bh[0]]),int(repeat[mh[0]])-int(repeat[bh[0]]),
              obs[mh[:k]].mean()-obs[bh[:k]].mean()]
    assert np.isfinite(x).all()
    return x


def shuffled_sizes(sizes):
    rng=np.random.default_rng(6126)
    groups=np.lexsort((rng.random(len(sizes)),sizes))
    result=np.empty_like(groups)
    for block in np.array_split(groups,max(1,len(groups)//24)):
        shuffled=rng.permutation(block)
        result[shuffled]=np.roll(shuffled,int(rng.integers(1,len(block))))
    assert len(np.unique(result))==len(result) and np.all(result!=np.arange(len(result)))
    return result


def fit(x,fit_mask,check,delta,training_y):
    z=x[fit_mask]
    mean,scale=z.mean(0),z.std(0)
    scale=np.where(scale>1e-9,scale,1.)
    z=(z-mean)/scale
    bias=training_y.mean()
    w=np.linalg.solve(z.T@z/len(z)+np.eye(z.shape[1])*RIDGE,z.T@(training_y-bias)/len(z))
    value=(x-mean)@(w/scale)+bias
    gain=[0. if t is None else float(np.mean(np.where(value[check]>t,delta[check],0.))) for t in THRESHOLDS]
    cut=THRESHOLDS[int(np.argmax(gain))]
    selected=(value>cut) if cut is not None else np.zeros(len(x),bool)
    return selected,dict(intercept=float(bias),coefficients=w.tolist(),train_mean=mean.tolist(),train_std=scale.tolist(),
                         threshold=cut,calibration_delta=gain,calibration_selected=int(selected[check].sum()))


def run(shards,seed):
    d,receipt=inputs()
    f,i,t,y,b,cal=(d[k] for k in ("f","i","t","y","b","prior"))
    keys=pl.DataFrame(dict(feed_id=f,item_id=i,target=y))
    folder=PRED if shards==512 else PRED/str(shards)
    nn,source=scores("hstu",seed,"adapt",keys,keys,folder)
    official_keys,old,new=arrays("val")
    assert official_keys.cast(keys.select(KEYS).schema).equals(keys.select(KEYS))
    st,n=components(f);ts=t[st];eligible=cal[st];u=sup("val","uid")
    boundary=np.sort(ts[eligible])[eligible.sum()*2//3]
    hold=eligible&(ts>=boundary)
    fit_pool=eligible&(ts<boundary)
    early=fit_pool&~np.isin(u,np.unique(u[hold&(u>0)]))
    assert early.sum()>1500 and hold.sum()>750 and ts[early].max()<ts[hold].min()
    assert not np.intersect1d(u[early&(u>0)],u[hold&(u>0)]).size
    # No outer labels enter feature building, training or threshold selection.
    x=build_features(b,nn,f,i,old|new,old&new)
    fc,yc=f[cal],y[cal]
    donor=per_feed_ndcg(fc,yc,nn[cal])[1]-per_feed_ndcg(fc,yc,b[cal])[1]
    difference=np.zeros(len(st),"f8");difference[eligible]=donor
    order=shuffled_sizes(n[early])
    delta=difference[early]
    sham=delta[order]
    gates={};models={}
    for arm,label in (("real",delta),("shuffled",sham)):
        gates[arm],models[arm]=fit(x,early,hold,difference,label)
    judge=official_scorer();w={}
    for name,feeds in (("early",(ts>FIT_END)&(ts<=TUNE_END)),("late",ts>TUNE_END)):
        rr=np.repeat(feeds,n);ff,ii,yy=f[rr],i[rr],y[rr]
        base=assess(b[rr],ff,ii,yy,judge);actual=assess(nn[rr],ff,ii,yy,judge)
        diff=actual["ndcg"]-base["ndcg"]
        out={"feeds":len(diff),"oracle_delta":float(np.maximum(diff,0).mean()),
             "standalone_hstu_delta":float(diff.mean()),"base_ndcg":float(base["ndcg"].mean()),"arms":{}}
        stat={}
        for arm in ("real","shuffled"):
            sel=gates[arm][feeds]
            v=np.where(np.repeat(sel,n[feeds]),nn[rr],b[rr])
            m=assess(v,ff,ii,yy,judge) if sel.any() else base
            assert np.allclose(m["ndcg"]-base["ndcg"],np.where(sel,diff,0),atol=1e-15)
            stat[arm]=m
            out["arms"][arm]=dict(selected=int(sel.sum()),selected_better=int((sel&(diff>1e-12)).sum()),
                selected_worse=int((sel&(diff< -1e-12)).sum()),ndcg=float(m["ndcg"].mean()),vs_base=compare(m,base,yy))
        out["real_vs_shuffled"]=compare(stat["real"],stat["shuffled"],yy)
        w[name]=out
        print(shards,seed,name,out["arms"]["real"],"vs_shuffled",out["real_vs_shuffled"]["delta"],flush=True)
    info=dict(source=source,shards=shards,seed=seed,base_receipt=receipt["prior_sha256"],ridge=RIDGE,
              features=FEATURES,threshold_grid=THRESHOLDS,train_feeds=int(early.sum()),select_feeds=int(hold.sum()),
              removed_train_feeds_for_later_buyer=int((fit_pool&~early).sum()),same_known_buyers_in_both=0,
              boundary_timestamp=int(boundary),matched_shuffle_abs_length_change=
              np.quantile(np.abs(n[early]-n[early][order]),[0,.5,.95,1]).tolist(),
              models=models,waves=w)
    (HERE/f'evaluation-{shards}-{seed}.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--shards',type=int,choices=(128,512),default=512)
    parser.add_argument('--seed',type=int,default=42)
    a=parser.parse_args();run(a.shards,a.seed)
