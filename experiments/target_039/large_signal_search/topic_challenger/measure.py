import json
from pathlib import Path
import numpy as np
import polars as pl
import lightgbm as lgb
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,BINS,transfer,official_scorer
from ..exact_covisits.recent.release import apply
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.data import HERE as EXACT
HERE=Path(__file__).resolve().parent
TARGET=.39-.3715796696
def main():
    raw,fit,_,bases,_=baselines();keys,old,new=arrays('val')
    meta=pl.read_parquet('/tmp/avito-episode-return/ranking.parquet').sort('feed_id','item_id')
    assert keys.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    assert keys.cast(meta.select('feed_id','item_id').schema).equals(meta.select('feed_id','item_id'))
    weights=json.loads((EXACT/'submission.json').read_text())['calibration']
    f,i,t,y=[raw[k].to_numpy() for k in ['feed_id','item_id','timestamp','target']]
    b=apply(bases['choice_release'],old,new,f,weights);a,n=components(f)
    history=meta['prob_real'].to_numpy();topic=meta['group_node'].to_numpy();covered=meta['covered'].to_numpy()
    rank=b.copy();eligible=np.zeros(len(a),bool);stats=[];candidate=np.full(len(a),-1,'i4')
    for j,(s,k) in enumerate(zip(a,n)):
        sl=slice(s,s+k);z=topic[sl];ss=b[sl];hh=history[sl];direct=old[sl]|new[sl]
        order=np.lexsort((i[sl],-ss));lead=order[0];mask=(z>=0)&covered[sl]&(z!=z[lead])
        if not mask.any():stats.append(np.zeros(20));continue
        eligible[j]=True;w=np.flatnonzero(mask);picked=w[np.lexsort((i[sl][w],-ss[w],-hh[w]))[0]]
        c=z==z[picked];candidate[j]=z[picked];head=z==z[lead]
        corder=order[c[order]];mass=np.exp((ss-ss.max()).astype(float))
        # Integer-valued dense ranks preserve every baseline tie exactly after writing float32 scores.
        dense=np.unique(ss,return_inverse=True)[1]
        rank[sl]=dense+k*c
        denom=mass.sum();rr=np.flatnonzero(c[order]);lead_h=hh[lead] if covered[sl][lead] else 0
        stats.append([np.log1p(k),np.log1p(c.sum()),c.mean(),head.mean(),ss[corder[0]]-ss[lead],(rr[0]+1)/k,
          np.log1p(rr[0]),mass[c].sum()/denom,mass[head].sum()/denom,hh[picked],lead_h,hh[picked]-lead_h,
          np.unique(z[mask]).size, np.mean(direct[c]),direct[lead],np.sum(c[order[:5]]),np.sum(c[order[:10]]),
          ss[c].mean()-ss.mean(), float(covered[sl].mean()),np.std(ss)])
    X=np.array(stats,dtype='f4');nd0,_=ranked_metrics(b,f,i,y);nd1,_=ranked_metrics(rank,f,i,y);delta=nd1-nd0
    a_fit=fit[a]&eligible;times=t[a];cut=int(np.quantile(times[a_fit],.7));learn=a_fit&(times<=cut);cal=a_fit&(times>cut)
    assert times[learn].max()<times[cal].min()
    rng=np.random.default_rng(92711);wrong=delta.copy();bins=np.digitize(n,[20,50,120,220])
    for bucket in np.unique(bins):
        m=learn&(bins==bucket);wrong[m]=rng.permutation(delta[m])
    def model(label):
        pars=dict(objective='regression',num_leaves=7,min_data_in_leaf=140,learning_rate=.04,lambda_l2=28,
                  max_bin=30,num_threads=3,force_col_wise=True,verbosity=-1,seed=39821)
        m=lgb.train(pars,lgb.Dataset(X[learn],label=label[learn]),num_boost_round=90)
        p=m.predict(X,num_threads=3);return p+np.mean(delta[cal]-p[cal])
    v=model(delta);ctrl=model(wrong);judge=official_scorer()
    res={};bins_public=json.loads(BINS.read_text())['bins']
    for wave,m in [('early',(times>FIT_END)&(times<=TUNE_END)),('late',times>TUNE_END)]:
        use=m&eligible;dat=delta[m];el=eligible[m]
        def observe(act):
            keep=act[m]&el;d=dat*keep
            deployed=np.where(np.repeat(act&eligible,n),rank,b);mask=np.repeat(m,n)
            j=judge(pl.DataFrame(dict(feed_id=f[mask],score=deployed[mask],target=y[mask])))['ndcg']
            np.testing.assert_allclose(j,nd0[m].mean()+d.mean(),atol=1e-12,rtol=0)
            return dict(actions=int(keep.sum()),help=int((d>1e-12).sum()),harm=int((d< -1e-12).sum()),
                 flat=int((np.abs(d[keep])<=1e-12).sum()),delta=float(d.mean()),public_mix=transfer(d,n[m],bins_public))
        g=dat[dat>1e-12];loss=-dat[dat< -1e-12];upper=float(np.maximum(dat,0).mean());lower=float(np.minimum(dat,0).mean())
        req={}
        for fraction in (.1,.2,.4,1):
            # Fraction of ALL feeds selected; assume only non-neutral bets and class-conditional payoffs like the measured actions.
            rate=(TARGET/fraction+loss.mean())/(g.mean()+loss.mean());req[str(fraction)]=float(rate)
        res[wave]=dict(feeds=int(m.sum()),eligible=int(use.sum()),unconditional=observe(eligible),learned=observe(v>0),
           shuffled=observe(ctrl>0),bounds=[lower,upper],mean_gain_when_right=float(g.mean()),mean_loss_when_wrong=float(loss.mean()),
           required_hit_rate_if_all_non_neutral_and_same_class_payoffs=req,
           min_perfect_fixes_for_target=int(np.searchsorted(np.cumsum(np.sort(g)[::-1]),TARGET*m.sum())+1) if g.sum()>=TARGET*m.sum() else None,
           target=TARGET)
    (HERE/'results.json').write_text(json.dumps(dict(training=int(learn.sum()),calibration=int(cal.sum()),cut=cut,waves=res),indent=2,allow_nan=False)+'\n')
    print(res,flush=True)
if __name__=='__main__':main()
