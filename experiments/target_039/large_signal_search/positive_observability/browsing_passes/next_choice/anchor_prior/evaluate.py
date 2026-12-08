"""Score first-item proposals and quantify the oracle gap on the very same remaining candidates."""
import json
import numpy as np
from .priors import WORK,SOURCE,ARCHIVE,HERE,NAMES,save,priors
from ..infer import KEYS
from ..evaluate import GRID
from .....metric_calibrated_training.policy.method import segment_indices
from .....target_guided_updates.evaluate import assess,compare,official_scorer


def data():
    d=dict(np.load(ARCHIVE));x=np.load(WORK/'scores.npy',mmap_mode='r');return d,x


def full():
    d,x=data();f,i,b,y,off=(d[k] for k in ('f','i','b','y','off'))
    pools={k:segment_indices(off,np.flatnonzero(d[k])) for k in ('fit','cal','early','late')}
    idx,o=pools['fit'];sz=np.diff(o);w=1/(len(sz)*np.repeat(sz,sz))
    def rms(v):
        q=v.astype('f8');q-=np.repeat(np.add.reduceat(q,o[:-1])/sz,sz);return np.sqrt(w@(q**2))
    scales=np.array([rms(b[idx])/rms(x[a,0,idx]) for a in range(len(NAMES))])
    judge=official_scorer()
    def score(p,k,t,weight,factor=None):
        if factor is None:factor=scales[p]
        rr=pools[t][0];z=(b[rr].astype('f8')+factor*weight*x[p,k,rr].astype('f8')).astype('f4')
        return assess(z,f[rr],i[rr],y[rr])
    refs={p:assess(b[r],f[r],i[r],y[r],judge) for p,(r,_x) in pools.items() if p!='fit'}
    result={}
    for j,name in enumerate(NAMES):
        cal=[float((score(j,0,'cal',a)['ndcg']-refs['cal']['ndcg']).mean()) for a in GRID]
        selected=GRID[int(np.argmax(cal))];waves={}
        for p in ('early','late'):
            rr=pools[p][0];wave={'baseline':float(refs[p]['ndcg'].mean())}
            for tag,weight in [('selected',selected),('fixed_eighth',.125)]:
                q={k:score(j,h,p,weight) for h,k in enumerate(KEYS)}
                rec={k:dict(ndcg=float(v['ndcg'].mean()),**compare(v,refs[p],y[rr])) for k,v in q.items()}
                rec['real_minus_sham']=compare(q['real'],q['sham'],y[rr]);rec['real_minus_real_fake']=compare(q['real'],q['real_fake'],y[rr])
                unit=score(0,0,p,weight)
                rec['real_minus_unit']=compare(q['real'],unit,y[rr])
                rec['real_minus_unit_common_scale']=compare(score(j,0,p,weight,scales[0]),unit,y[rr])
                wave[tag]=rec
            waves[p]=wave
        result[name]=dict(cal_grid=GRID,cal=cal,selected=selected,scale=float(scales[j]),waves=waves)
        print(name,selected,[(p,round(waves[p]['fixed_eighth']['real']['delta'],7)) for p in waves],flush=True)
    save('ranking',result)


def oracle_gap():
    d,x=data();f,i,b,y,off=(d[k] for k in ('f','i','b','y','off'));sz=np.diff(off)
    old=np.load(SOURCE/'val.npz');valid=old['valid'];seed=old['seed'];obs=old['observed_real']
    old_report=json.loads((HERE.parent/'ranking.json').read_text())['observed']
    prior_fit=json.loads((HERE/'temperatures.json').read_text());weight=old_report['chosen'];scale=old_report['scale']['common']
    pool={};yrow=valid.repeat(sz);yrow[seed[valid]]=False;fg=np.repeat(np.arange(len(sz)),sz)
    for p in ('fit','cal','early','late'):pool[p]=np.flatnonzero(yrow&d[p][fg])
    z=x[1,0,:];fractions=np.array([0.,.05,.1,.25,.5,1.])
    scores=np.array([b.astype('f8') for lam in fractions])
    for j in np.flatnonzero(valid):
        r=np.arange(off[j],off[j+1]);b0=b[r].astype('f8');a=seed[j]-r[0]
        q=np.exp(b0-b0.max());q/=q.sum()
        ptemp=priors(b0,i[r],prior_fit)[0][1];d0=ptemp/(1-q);d0=d0.sum()-d0
        n0=d0*np.exp(z[r].astype('f8'));d1=1/(1-q[a])
        mult=np.exp(obs[r].astype('f8'));base_loo=np.arange(len(r))!=a
        n1=mult/(q[base_loo]@mult[base_loo])
        for j0,lam in enumerate(fractions):
            ratio=((1-lam)*n0+lam*n1)/((1-lam)*d0+lam*d1)
            scores[j0,r]+=weight*scale*np.log(ratio)
    judge=official_scorer();out={'fractions':fractions.tolist(),'oracle_weight':weight,'oracle_rms_scale':scale}
    for p in ('cal','early','late'):
        r=pool[p];ref=assess(b[r],f[r],i[r],y[r],judge)
        effect=[]
        for q in scores:
            pred=assess(q[r].astype('f4'),f[r],i[r],y[r],judge if len(effect) in (0,len(scores)-1) else None)
            effect.append(dict(ndcg=float(pred['ndcg'].mean()),**compare(pred,ref,y[r])))
        ceiling=effect[-1]['delta']
        for e in effect:e['fraction_of_revealed_gain']=float(e['delta']/ceiling) if ceiling else None
        if p!='cal':
            prev=old_report['waves'][p]['selected']['real']['delta']
            assert abs(ceiling-prev)<1e-5
        out[p]={'feeds':len(ref['ndcg']),'baseline_ndcg':float(ref['ndcg'].mean()),'effects':effect}
    ordinary={}
    full_report=json.loads((HERE/'ranking.json').read_text())['calibrated']
    # Also take the actual full-slate correction fixed by its operational calibration, evaluating only the oracle rows.
    for p in ('early','late'):
        r=pool[p];ref=assess(b[r],f[r],i[r],y[r]);a=full_report['selected'];s=full_report['scale']
        q=assess((b[r].astype('f8')+a*s*z[r]).astype('f4'),f[r],i[r],y[r])
        ordinary[p]=dict(weight=a,**compare(q,ref,y[r]))
    out['operationally_calibrated_on_full_prior']=ordinary
    save('oracle-fraction',out)

if __name__=='__main__':full();oracle_gap()
