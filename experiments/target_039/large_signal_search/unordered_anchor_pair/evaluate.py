"""Distinguished latent position within an unordered positive pair, with exact marginal predictions."""
from itertools import combinations
import json

import numpy as np

from .source import HERE,WORK,raw_features
from ..model_agreement.library import DATA
from ..model_agreement.menu_router.evaluate import STAGE
from ..target_guided_updates.evaluate import assess, official_scorer

ARMS=('positive_order','shuffled_order','order_of_zeros')
TAU=(.25,.5,1.,2.,4.)
THETA=(0.,.25,.5,1.,2.)
DOSE=(0.,1/16,1/8,1/4,.5,1.,2.)


def load_role_scores(f,i):
    st=STAGE/'val'
    def load(k):return np.load(st/(k+'.npy'),mmap_mode='r')
    assert np.array_equal(load('feed'),f) and np.array_equal(load('item'),i)
    arrays=[load(k) for k in ('x','rank','user_cos','cos','match','cat')]
    coef=np.load(WORK/'coef.npy')
    out=np.empty((len(f),len(coef)),'f8')
    for l in range(0,len(f),12288):
        r=min(len(f),l+12288)
        x,rank,uc,cos,match,cat=[a[l:r] for a in arrays]
        phi=raw_features(x,rank,uc,cos[:,:8],(match[:,:8]&1)>0,cat)
        out[l:r]=phi@coef.T
    return out


def pair_terms(w,d,theta,off,groups,observed):
    t=theta*d/2
    plus=w*np.exp(t);minus=w*np.exp(-t)
    zplus=np.add.reduceat(plus,off[:-1])
    zminus=np.add.reduceat(minus,off[:-1])
    diag=np.add.reduceat(w*w,off[:-1])
    z=zplus*zminus-diag
    assert z.min()>0
    inclusion=(plus*(zminus[groups]-minus)+minus*(zplus[groups]-plus))/z[groups]
    np.testing.assert_allclose(np.add.reduceat(inclusion,off[:-1]),2,rtol=2e-8,atol=2e-8)
    ab=observed
    likelihood=(plus[ab[:,0]]*minus[ab[:,1]]+plus[ab[:,1]]*minus[ab[:,0]])/z[groups[ab[:,0]]]
    return -np.log(likelihood),inclusion


def audit(w,d,theta,off,g,marginal,observed,nll):
    rng=np.random.default_rng(34723)
    menus=observed[(np.diff(off)[g[observed[:,0]]]<=75)]
    chosen=rng.choice(len(menus),size=40,replace=False)
    worst=0
    mapping={row[0]:raw for raw,row in enumerate(observed)}
    for idx in chosen:
        actual=menus[idx]
        feed=g[actual[0]]; a,b=off[feed:feed+2]
        left,right=np.array(list(combinations(range(a,b),2))).T
        raw=w[left]*w[right]*np.cosh(theta*(d[left]-d[right])/2)
        p=raw/raw.sum()
        v=np.bincount(left-a,weights=p,minlength=b-a)+np.bincount(right-a,weights=p,minlength=b-a)
        diff=np.max(abs(v-marginal[a:b]))
        assert diff<1e-10
        logp=-np.log(p[(left==actual[0])&(right==actual[1])][0])
        assert abs(logp-nll[mapping[actual[0]]])<1e-10
        worst=max(worst,diff)
    return float(worst)


def main():
    z=np.load(DATA);f,i,y,b,off=(z[k] for k in ('f','i','y','b','off'))
    sizes=np.diff(off);g=np.repeat(np.arange(len(sizes)),sizes)
    K=np.add.reduceat(y,off[:-1])
    assert K.min()>0
    obs=np.where((y==1)&(K[g]==2))[0].reshape(-1,2)
    assert np.array_equal(g[obs[:,0]],g[obs[:,1]]) and len(obs)==(K==2).sum()
    pair_feed=g[obs[:,0]]
    fit=z['fit']
    d=load_role_scores(f,i)
    d-=np.repeat(np.add.reduceat(d,off[:-1],axis=0)/sizes[:,None],sizes,axis=0)
    scale=np.sqrt(np.mean(d[fit[g]]**2,axis=0))
    assert scale.min()>1e-5
    d=np.clip(d/scale,-4,4)
    base=b.astype('f8')-np.maximum.reduceat(b,off[:-1])[g]
    def weights(tau):
        w=np.exp(tau*base)
        return w/np.add.reduceat(w,off[:-1])[g]
    zeros=np.zeros(len(f))
    tau_curve=[]
    for tau in TAU:
        nll,_=pair_terms(weights(tau),zeros,0.,off,g,obs)
        tau_curve.append(float(nll[fit[pair_feed]].mean()))
    tau=TAU[int(np.argmin(tau_curve))];w=weights(tau)
    nll0,inclusion0=pair_terms(w,zeros,0.,off,g,obs)
    band=np.digitize(sizes,[51,120])
    discounts=1/np.log2(np.arange(K.max())+2);idcg=np.r_[0.,np.cumsum(discounts)]
    other=(K!=2)*K/idcg[K]
    pm=[];am=[]
    for group in range(3):
        s=fit&(band==group)
        pm.append(((K[s]==2).sum()+20*(K[fit]==2).mean())/(s.sum()+20))
        am.append((other[s].sum()+20*other[fit].mean())/(s.sum()+20))
    hit=np.asarray(pm)[band][g]/idcg[2];single=np.asarray(am)[band][g]*w
    ref=single+hit*inclusion0
    report=dict(features_rms=scale.tolist(),source_contrast=ARMS,temperature_grid=TAU,temperature_logloss=tau_curve,
                temperature=tau,theta_grid=THETA,dose_grid=DOSE,estimated_pair_probability_by_length=pm,
                other_target_mass_by_length=am,arms={},waves={})
    pred={};ll={};chosen={};unit={};geometry={}
    for j,arm in enumerate(ARMS):
        curve=[]
        for theta in THETA:
            v,_=pair_terms(w,d[:,j],theta,off,g,obs)
            curve.append(float(v[fit[pair_feed]].mean()))
        chosen[arm]=THETA[int(np.argmin(curve))]
        nll,p=pair_terms(w,d[:,j],chosen[arm],off,g,obs)
        lunit,punit=pair_terms(w,d[:,j],1.,off,g,obs)
        pred[arm]=np.log((single+hit*p)/ref)
        unit[arm]=np.log((single+hit*punit)/ref)
        ll[arm]=(nll,lunit)
        geometry[arm]=np.abs(d[obs[:,0],j]-d[obs[:,1],j])
        report['arms'][arm]=dict(theta=chosen[arm],fit_pair_logloss=curve,
            marginal_audit_max_error=audit(w,d[:,j],1.,off,g,punit,obs,lunit))
    sizes2=sizes
    def original_score(mask,delta,dose,judge=None):
        row=mask[g]
        p=(b[row].astype('f8')+dose*delta[row]).astype('f4')
        return assess(p,f[row],i[row],y[row],judge)
    for arm in ARMS:
        curve=[float(original_score(z['cal'],pred[arm],dose)['ndcg'].mean()) for dose in DOSE]
        report['arms'][arm].update(dose=DOSE[int(np.argmax(curve))],cal_full_ndcg=curve)
    zero_pred=np.zeros(len(f));judge=official_scorer()
    for period in ('fit','cal','early','late'):
        mask=z[period];row=mask[g]
        base_met=original_score(mask,zero_pred,0);pairmask=mask[pair_feed]
        def add(a):
            delta=a['ndcg']-base_met['ndcg'];yy=y[row]
            return dict(ndcg=float(a['ndcg'].mean()),delta=float(delta.mean()),
                  top1_helped=int((yy[a['top']]>yy[base_met['top']]).sum()),top1_hurt=int((yy[a['top']]<yy[base_met['top']]).sum()),
                  feeds_better=int((delta>1e-12).sum()),feeds_worse=int((delta< -1e-12).sum()))
        block=dict(menus=int(mask.sum()),K2=int(pairmask.sum()),base=float(base_met['ndcg'].mean()),exchangeable_pair_nll=float(nll0[pairmask].mean()))
        for arm in ARMS:
            a=report['arms'][arm]['dose'];real=report['arms'][ARMS[0]]['dose']
            nll,lunit=ll[arm]
            delta=nll-nll0;dunit=lunit-nll0
            block[arm]=dict(fixed_theta1_pair_nll_delta=float(dunit[pairmask].mean()),
                       selected_theta_pair_nll_delta=float(delta[pairmask].mean()),mean_positive_gap=float(geometry[arm][pairmask].mean()),
                       own=add(original_score(mask,pred[arm],a,judge if period in ('early','late') and arm==ARMS[0] else None)),
                       fixed_real=add(original_score(mask,pred[arm],real)),fixed_theta1_dose1=add(original_score(mask,unit[arm],1)))
        report['waves'][period]=block
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('tau',tau,[(k,v['theta'],v['dose']) for k,v in report['arms'].items()])
    for k,v in report['waves'].items():
        print(k,v['K2'],[(arm,v[arm]['selected_theta_pair_nll_delta'],v[arm]['own']['delta'],v[arm]['fixed_theta1_dose1']['delta']) for arm in ARMS],flush=True)

if __name__=='__main__': main()
