"""Full NDCG and actual error headroom under group-wise scoring, relative to the released two-period baseline."""
import json
import numpy as np
from .data import HERE,WORK
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import calibration,components,BINS,transfer,FIT_END,TUNE_END,official_scorer
from ..exact_covisits.recent.release import apply as release
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.audit.replay import gains
import polars as pl

def error_budget(f,i,y,base,topic):
    st,sz=components(f);rank,nd,_=gains(base,f,y,i);deep=(rank>30)&(y>0);reach10=reach30=0;oracle=[]
    for row,(a,n) in enumerate(zip(st,sz)):
        sl=slice(a,a+n);order=np.argsort(rank[sl]);z=topic[sl][order];v=y[sl][order];pos=np.flatnonzero(v>0);discount=1/np.log2(np.arange(2,n+2));ideal=discount[:len(pos)].sum()
        best=nd[row]
        for code in np.unique(z[pos]):
            if code<0:continue
            member=(z==code);yy=np.r_[v[member],v[~member]];best=max(best,float(yy@discount/ideal))
        for p in pos[pos>=30]:
            if z[p]<0:continue
            in_topic=1+int(np.sum(z[:p]==z[p]));reach10+=(in_topic<=10);reach30+=(in_topic<=30)
        oracle.append(best-nd[row])
    return {'deep_positives':int(deep.sum()),'can_reach_top10_by_boosting_correct_topic':int(reach10),'can_reach_top30_by_boosting_correct_topic':int(reach30),'actual_oracle_lift_one_best_topic_moved_to_top':float(np.mean(oracle))}

def main():
    rr,fit,_,archive,_=baselines();keys,old,new=arrays('val');assert keys.equals(rr.select('feed_id','item_id').cast(keys.schema))
    release_receipt=json.loads((HERE.parent/'exact_covisits/recent/submission.json').read_text())
    f,i,y,t=[rr[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']]
    base=release(archive['choice_release'],old,new,f,release_receipt['calibration']);st,n=components(f)
    d=dict(np.load(WORK/'val.npz'));assert np.array_equal(d['item'],i) and np.array_equal(y,d['target']) and np.array_equal(f,d['feed'][d['row']])
    signals=dict(np.load(WORK/'val-scores.npz'));out={'frozen':base};weights={}
    # Ratios of own and inferred pool utilities are estimated on common exchanges upstream, then frozen.
    for k,z in signals.items():out[k],weights[k]=calibration(base.astype(float),z,y,f,fit,st,n)
    cutoff=int(np.median(t[st][fit[st]]))
    for j,mm in [('first',fit&(t<=cutoff)),('second',fit&(t>cutoff))]:
        out['personal_'+j],weights['personal_'+j]=calibration(base.astype(float),signals['personal_residual'],y,f,mm,st,n)
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins'];res={'oof':int(np.unique(f[fit]).size),'weights':weights,'waves':{}}
    for name,s in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[s],i[s],y[s];starts,ns=components(ff);z0,n0,a0=gains(base[s],ff,yy,ii);np.testing.assert_allclose(n0.mean(),release_receipt['waves'][name]['choice_release']['all']['ndcg'],atol=1e-12,rtol=0)
        deep=(z0>30)&(yy>0);prevfirst=np.maximum.reduceat((z0==1)&(yy>0),starts)
        report={}
        for k,v in out.items():
            z,nd,a=gains(v[s],ff,yy,ii);delta=nd-n0;nowfirst=np.maximum.reduceat((z==1)&(yy>0),starts)
            np.testing.assert_allclose(judge(pl.DataFrame({'feed_id':ff,'score':v[s],'target':yy}))['ndcg'],nd.mean(),rtol=0,atol=1e-12)
            report[k]={'ndcg':float(nd.mean()),'delta':float(delta.mean()),'public_mix':float(transfer(delta,ns,bins)),'deep_contribution':float((a-a0)[deep].sum()/len(starts)),
                       'deep_to_top10':int(np.sum(deep&(z<=10))),'deep_to_top30':int(np.sum(deep&(z<=30))),'top1_fixed':int(np.sum(nowfirst&~prevfirst)),'top1_lost':int(np.sum(~nowfirst&prevfirst))}
        res['waves'][name]={'feeds':len(ns),'metrics':report,'headroom':error_budget(ff,ii,yy,base[s],d['topic'][s])}
    (HERE/'results.json').write_text(json.dumps(res,indent=2)+'\n');print(res['waves'],flush=True)
if __name__=='__main__':main()
