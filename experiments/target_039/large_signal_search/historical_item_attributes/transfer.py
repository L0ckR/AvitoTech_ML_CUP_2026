"""Single signed calibration of f4/f5 historical similarity over the sent public incumbent."""
import json
import numpy as np
from ..sequential_transducer.context_readout.fit import make_baseline
from ..target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer
from ..exact_covisits.revealed_anchor_choice.attributes.evaluate import fit_slate
from .profile import WORK,HERE


def main():
    d,b,fit,_=make_baseline()
    f,i,y,t=[d[k] for k in ('f','i','y','t')]
    with np.load(WORK/'val-signals.npz') as z:
        mask=z['covered'];cat=z['category'].astype('i4')
        x=np.column_stack([z['personal']-z['prior'],z['other']-z['prior']]).astype('f8')
    # Preserve scale/coverage within each feed+category; no density-of-coverage prediction.
    x[~mask]=0.
    _,group=np.unique(np.stack([f[mask],cat[mask]],axis=1),axis=0,return_inverse=True)
    totals=np.bincount(group)
    for j in range(2):
        col=x[mask,j];mean=np.bincount(group,weights=col)/totals;x[mask,j]=col-mean[group]
    st,size=components(f)
    rms=np.sqrt(np.mean(np.add.reduceat(x[:,0]**2,st)[fit[st]]/size[fit[st]]))
    x/=rms
    coef=[float(fit_slate(f[fit],y[fit],b[fit].astype('f8'),x[fit,j:j+1])[0]) for j in range(2)]
    judge=official_scorer();out={}
    for tag,m in [('fit5006',fit),('intermediate',d['prior']),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ref=assess(b[m],f[m],i[m],y[m],judge);result={}
        for name,j,w in [('personal',0,coef[0]),('other_buyer_same_weight',1,coef[0]),('other_buyer_own_weight',1,coef[1])]:
            values=(b[m].astype('f8')+x[m,j]*w).astype('f4')
            cur=assess(values,f[m],i[m],y[m],judge)
            result[name]=dict(ndcg=float(cur['ndcg'].mean()),**compare(cur,ref,y[m]))
        out[tag]=dict(base=float(ref['ndcg'].mean()),branches=result)
    data=dict(fields=['f4','f5'],rms=rms,signed_weights=coef,calibration='5006 historical cross-calibrated feeds, shared L2=.1, labels .75 truth+.25 teacher, within covered feed/category centered own-minus-category and sham-minus-category',
              caveat='Secondary test of incrementality after measuring standalone exact-choice accuracy. Held waves never optimized.',waves=out)
    (HERE/'transfer.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(coef,{k:[round(v['delta'],7) for v in w['branches'].values()] for k,w in out.items()},flush=True)


if __name__=='__main__':main()
