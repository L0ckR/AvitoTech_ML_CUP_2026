"""Does an exact listing win specifically against substitutes at the same logging depth?"""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,components,assess,compare,official_scorer
from .stage import WORK,HERE,NAMES
from .market import bank,probability
from .oracle import score_inside

GRID=(0.,.25,.5,1.)
def pairs(group,y,f,ix):
    pos=[];neg=[];w=[]
    groups,idx,size=np.unique(group[ix],return_index=True,return_counts=True)
    order=ix[np.argsort(group[ix],kind='stable')]
    off=np.r_[0,np.cumsum(size)]
    for j in np.flatnonzero(size>1):
        rr=order[off[j]:off[j+1]];ps=rr[y[rr]>0];ns=rr[y[rr]==0]
        if len(ps) and len(ns):
            pos.extend(np.repeat(ps,len(ns)));neg.extend(np.tile(ns,len(ps)))
    pos=np.asarray(pos);neg=np.asarray(neg)
    assert np.all(f[pos]==f[neg]) and np.all(group[pos]==group[neg])
    feeds,which,count=np.unique(f[pos],return_inverse=True,return_counts=True)
    return pos,neg,1./(len(feeds)*count[which])

def learn(x,b,pos,neg,mass):
    diff=x[pos]-x[neg]
    if diff.ndim==1:diff=diff[:,None]
    rms=np.maximum(np.sqrt(mass@(diff*diff)),.005);diff/=rms
    offset=b[pos].astype('f8')-b[neg]
    def obj(w):
        v=offset+diff@w
        return mass@np.logaddexp(0,-v)+.05*(w@w),diff.T@(-mass*expit(-v))+.1*w
    fit=minimize(obj,np.zeros(len(rms)),jac=True,method='L-BFGS-B',options={'gtol':1e-10,'ftol':1e-13})
    assert fit.success
    return fit.x/rms

def moved_slots(group,bb,i,delta):
    before=np.lexsort((i,-bb,group))
    after=np.lexsort((i,-bb,-(bb.astype('f8')+delta),group))
    out=bb.copy();out[after]=bb[before]
    return out

def main():
    p=np.load(WORK/'groups.npz');rows=np.load(WORK/'market.npy')
    d,b,old,meta=make_baseline();f,i,t,y,cal=[d[k] for k in ('f','i','t','y','prior')]
    assert np.array_equal(f,p['f']) and np.array_equal(i,p['i'])
    group=p['groups'][:,NAMES.index('cos95')];terms,inverse=np.unique(i,return_inverse=True)
    c=bank(rows,terms)
    rng=np.random.default_rng(728163);donor_swap=rng.integers(2,size=int(rows[:,7].max())+1,dtype='u1')
    sr=rows.copy();swap=donor_swap[rows[:,7]].astype(bool)
    sr[swap,1:3]=sr[swap,1:3][:,::-1]
    null=bank(sr,terms)
    np.testing.assert_array_equal(null[:,:,0],c[:,:,0]);np.testing.assert_array_equal(null[:,:,1:].sum(2),c[:,:,1:].sum(2))
    signal=probability(c)[inverse];noise=probability(null)[inverse]
    ordinary=signal[:,1];special=signal[:,0]-signal[:,1];sham=noise[:,0]-noise[:,1]
    input={'ordinary':ordinary[:,None],'real':np.column_stack((ordinary,special)),'sham':np.column_stack((ordinary,sham))}
    report={};pos,neg,mass=pairs(group,y,f,np.flatnonzero(old))
    theta={k:learn(x,b,pos,neg,mass) for k,x in input.items()}
    delta={k:x@theta[k] for k,x in input.items()}
    judge=official_scorer()
    def eval_(m,dose,signal,check=None):
        s=moved_slots(group[m],b[m],i[m],dose*signal[m])
        if not dose:assert np.array_equal(s.view('u4'),b[m].view('u4'))
        return assess(s,f[m],i[m],y[m],check)
    calgrid={k:[float(eval_(cal,a,z)['ndcg'].mean()) for a in GRID] for k,z in delta.items()}
    alpha={k:GRID[int(np.argmax(x))] for k,x in calgrid.items()}
    support=(c.sum((1,2))[inverse]>0)
    for wave,m in [('fit',old),('calibration',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        yy=y[m];ff=f[m];ii=i[m];g=group[m];r=assess(b[m],ff,ii,yy,judge)
        base=float(r['ndcg'].mean());maxr=r['rank'];aa,nn,ww=pairs(group,y,f,np.flatnonzero(m))
        has_any=np.bincount(g,weights=(special[m]!=0).astype('i4'),minlength=len(f))[g]>0
        hassupport=np.bincount(g,weights=support[m].astype('i4'),minlength=len(f))[g]>0
        def ceiling(sup):
            # Optimistic: move every item in any group containing a supported item.
            gmask=np.where(sup,g,np.arange(len(g))+len(f))
            v=score_inside(gmask,maxr,yy.astype('i4'),ii)
            return float((assess(v,ff,ii,yy)['ndcg']-r['ndcg']).mean())
        out={};actual={}
        for k,z in delta.items():
            own=eval_(m,alpha[k],z,judge);common=eval_(m,alpha['real'],z);unit=eval_(m,1.,z,judge)
            actual[k]=(own,common,unit)
            out[k]={'own':compare(own,r,yy),'common':compare(common,r,yy),'unit':compare(unit,r,yy)}
        contrast={k:{c:compare(actual['real'][j],actual[k][j],yy) for j,c in enumerate(['own','common','unit'])} for k in ('sham','ordinary')}
        oracle={'any_market_record':ceiling(hassupport),'nonzero_specialty':ceiling(has_any)}
        rec=dict(feeds=len(r['ndcg']),oracle_with_previous_source=oracle,base=base,informative_pairs=len(aa),
            informative_feeds=len(np.unique(f[aa])),pairs_distinct_specialty=int((special[aa]!=special[nn]).sum()),
            pairs_have_two_distinct_nonzero_scores=int(((special[aa]!=0)&(special[nn]!=0)&(special[aa]!=special[nn])).sum()),
            arms=out,real_contrasts=contrast)
        report[wave]=rec
        print(wave,rec['informative_pairs'],rec['pairs_distinct_specialty'],oracle,{k:(round(v['own']['delta'],8),round(v['unit']['delta'],8)) for k,v in out.items()},flush=True)
    (HERE/'pilot.json').write_text(json.dumps(dict(prior_grid=calgrid,weights={k:w.tolist() for k,w in theta.items()},alpha=alpha,
       score_names={'ordinary':['distant'],'real':['distant','close_minus_distant'],'sham':['distant','shuffled_close_minus_distant']},
       baseline_sha=meta['prior_sha256'],source_triples=len(rows),source_triples_swapped=int(swap.sum()),waves=report),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
