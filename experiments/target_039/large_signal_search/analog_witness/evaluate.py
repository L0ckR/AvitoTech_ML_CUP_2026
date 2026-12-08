"""Evaluate material displacement across complete feeds, retaining non-matches and false positives."""
import argparse
import json
import numpy as np
import polars as pl
from .stage import HERE,WORK,RECENT,KEY,ID
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,depths
from ..exact_covisits.recent.data import HERE as EXACT
from ..cross_category_audience.evaluate import combine
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer,BINS,transfer
from ..organic_choices.evaluate import baselines

C=['donors','options','best','hit95','hit985','cos95','hit90','multi95']
def transform(values):
    d,g,b,h,s,m,w,v=values.T
    return dict(fraction=h/np.maximum(d,1),strict=(s>0).astype('f4'),near=(h>0).astype('f4'),both=(v>0).astype('f4'),
                best=b,available=np.log1p(g),rate90=w/np.maximum(d,1),rate985=s/np.maximum(d,1),
                excess=m/np.maximum(d,1))

def signals(arr,missing):
    real,null=[transform(arr[:,a]) for a in range(2)]
    good=(arr[:,0,0]>0)&(arr[:,1,0]>0)
    def residual(k):
        return (real[k]-null[k])*good
    def own(k):
        return real[k]*missing
    def other(k):
        return null[k]*missing
    return {'primary':[residual('fraction')*missing],'own':[own('fraction')],'matched':[other('fraction')],
            'all':[residual('fraction')],'strict':[residual('strict')*missing],
            'maximum':[residual('best')*missing],'opportunity':[residual('available')*missing],
            'joint_real':[own(k) for k in ['available','rate90','fraction','strict','both']],
            'joint_matched':[other(k) for k in ['available','rate90','fraction','strict','both']],
            'joint_difference':[residual(k)*missing for k in ['available','rate90','fraction','strict','both']]}

def frozen(anchor,signals,feed,c):
    a,n=components(feed)
    x=[anchor.astype(float)]
    for v,scale in zip(signals,c['scale'],strict=True):
        value=v.astype(float);x.append((value-np.repeat(np.add.reduceat(value,a)/n,n))/scale)
    return (np.column_stack(x)@np.asarray(c['coef'])).astype('f4')

def flags(split,name):
    if name=='lag':
        assert split=='val'
        return [np.fromfile(RECENT/('lag-'+k)/'flags.bin',dtype='u1').reshape(-1,2)[:,0]>0 for k in ('old','recent')]
    return list(arrays(split)[1:])

def main(name):
    raw,fit,_,bases,receipt=baselines()
    f,t,i,y=[raw[k].to_numpy() for k in [KEY,'timestamp',ID,'target']]
    st,sz=components(f)
    ix,older,new=arrays('val')
    assert ix.cast(raw.select(KEY,ID).schema).equals(raw.select(KEY,ID))
    old,new=flags('val',name);miss=~(old|new)
    base_w=json.loads((EXACT/'submission.json').read_text())['calibration']
    base=apply(bases['choice_release'],old,new,f,base_w)
    evidence=np.fromfile(WORK/(name+'-val')/'scores.bin',dtype='f4').reshape(-1,2,len(C))
    num=len(raw)
    assert len(evidence)==num and np.isfinite(evidence).all() and np.min(evidence)>=0
    assert np.max(evidence[:,:,0])<=32 and (evidence[:,:,4]<=evidence[:,:,3]).all() and (evidence[:,:,3]<=evidence[:,:,0]).all()
    masks=signals(evidence,miss);sc={'base':base};weights={}
    if name=='lag':
        weights=json.loads((HERE/'recent-results.json').read_text())['weights']
        for k,v in masks.items():sc[k]=frozen(base,v,f,weights[k])
    else:
        for k,v in masks.items():
            sc[k],weights[k]=combine(base.astype(float),v,y,fit,f)
    out={};judge=official_scorer();bins=json.loads(BINS.read_text())['bins']
    for wave,keep in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[keep],i[keep],y[keep];a,n=components(ff)
        nd={};top={}
        for k,ss in sc.items():
            vals=ss[keep];nd[k],top[k]=ranked_metrics(vals,ff,ii,yy)
            np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=vals)))['ndcg'],atol=1e-12,rtol=0)
        if name!='lag':np.testing.assert_allclose(json.loads((EXACT/'submission.json').read_text())['waves'][wave]['choice_release']['all']['ndcg'],nd['base'].mean(),atol=1e-12)
        r=depths(base[keep],ff,ii,yy)
        def contrast(k,ref):
            z=nd[k]-nd[ref]
            rr=depths(sc[k][keep],ff,ii,yy)
            return dict(delta=float(z.mean()),public_length_mix=transfer(z,n,bins),ndcg=float(nd[k].mean()),
                first_fixed=int(((yy[top[k]]>0)&(yy[top[ref]]==0)).sum()),first_lost=int(((yy[top[k]]==0)&(yy[top[ref]]>0)).sum()),
                gained_31_to_10=int(((yy==1)&(r>30)&(rr<=10)).sum()),lost_10_to_31=int(((yy==1)&(r<=10)&(rr>30)).sum()),
                short=float(z[n<=50].mean()),middle=float(z[(n>50)&(n<120)].mean()),long=float(z[n>=120].mean()))
        x=evidence[keep];mm=miss[keep];m=mm&(x[:,0,3]>0);s=mm&(x[:,0,4]>0)
        out[wave]=dict(feeds=len(n),candidates=len(yy),uncovered=int(mm.sum()),uncovered_positives=int(((yy==1)&mm).sum()),
                       matched_new95=int(m.sum()),matched_new985=int(s.sum()),new_positive95=int((m&(yy>0)).sum()),new_positive985=int((s&(yy>0)).sum()),
                       paired_support=int(((x[:,0,0]>0)&(x[:,1,0]>0)&mm).sum()),baseline=float(nd['base'].mean()),
                       control_new95=int((mm&(x[:,1,3]>0)).sum()),control_new_positive95=int((mm&(x[:,1,3]>0)&(yy>0)).sum()),
                       deep_positive_available=int((m&(yy>0)&(r>30)).sum()),vs_base={k:contrast(k,'base') for k in masks},
                       own_vs_matched=contrast('own','matched'),joint_vs_matched=contrast('joint_real','joint_matched'))
    note=dict(fit_feeds=int(np.unique(f[fit]).size),weights=weights,waves=out)
    (HERE/(name+'-results.json')).write_text(json.dumps(note,indent=2,allow_nan=False)+'\n')
    for k,v in out.items():print(name,k,v['matched_new95'],v['new_positive95'],{j:round(m['delta'],6) for j,m in v['vs_base'].items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bank',choices=['recent','lag','old']);main(p.parse_args().bank)
