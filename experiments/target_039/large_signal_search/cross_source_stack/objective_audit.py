"""Check zero-step directional derivatives of target objectives and their label-dependent normalizations."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit,logsumexp,softmax
from scipy.optimize import brentq
from scipy.stats import rankdata

from ..target_guided_updates.consensus.evaluate import inputs
from ..target_guided_updates.evaluate import assess,components,digest
from ..supervised_item_identity.crossed_context.evaluate import CROSS,save

HERE=Path(__file__).resolve().parent
OBJ=('ce_per_feed','ce_gain_over_idcg','pair_as_coded','pair_fixed_denominator','pair_uniform')
DIRS=('temperature','rank_percentile')
# Increasing temperature here means increasing the multiplier of logits; beta=0 corresponds to 1*b.
EPS=1e-4


def summaries(b,y,direction,rank):
    """Derivatives of L(b + beta*x) at zero. Candidate probabilities are fixed only in the data-generating toy."""
    y=np.array(y,dtype=float);b=np.array(b,dtype=float)
    n=len(y);pos=np.flatnonzero(y);neg=np.flatnonzero(1-y); k=len(pos)
    assert k and len(neg)
    disc=1/np.log2(rank+1.)
    ideal=np.sum(1/np.log2(np.arange(k)+2.))
    local=np.abs(disc[pos,None]-disc[neg])
    # This total is a deterministic function of slate length (all distinct ranks), independent of which items receive 1.
    desc=np.sort(disc)[::-1]
    exogenous=float(desc@(n-1-2*np.arange(n)))
    grads={};losses={};fd={};curv={}
    out={}
    for key,x in direction.items():
        x=np.asarray(x,dtype=float);d=(x[pos,None]-x[neg]).ravel()
        z=(b[pos,None]-b[neg]).ravel()
        p=softmax(b)
        ce=float(p@x-np.mean(x[pos]));v=float(p@(x-p@x)**2)
        local_dtheta={
            OBJ[0]:(ce,v),OBJ[1]:(ce*k/ideal,v*k/ideal),
        }
        weights=(local.ravel()/local.sum(),local.ravel()/exogenous,np.ones(len(z))/len(z))
        for name,mass in zip(OBJ[2:],weights):
            s=expit(-z)
            local_dtheta[name]=(float(mass@(-s*d)),float(mass@(s*(1-s)*d*d)))
        def all_loss(beta):
            score=b+beta*x
            ce=logsumexp(score)-score[pos].mean()
            likelihood=np.logaddexp(0,-(z+beta*d))
            return [ce,ce*k/ideal,*[w@likelihood for w in weights]]
        below=np.asarray(all_loss(-EPS));above=np.asarray(all_loss(EPS));at=all_loss(0)
        for j,name in enumerate(OBJ):
            g,h=local_dtheta[name];fd=(above[j]-below[j])/(2*EPS)
            assert abs(fd-g)<2e-7
            out[key,name]=(g,h,float(at[j]),float(fd))
    return out


def data_block(f,i,y,b,mass=None):
    st,n=components(f)
    if mass is None:mass=np.full(len(st),1./len(st))
    ranks=assess(b,f,i,y)['rank']
    contributions=np.zeros((len(st),len(DIRS),len(OBJ),4))
    first=[];positives=[];ties=0
    for j,(a,size) in enumerate(zip(st,n)):
        sl=slice(a,a+size);score=b[sl].astype(float);label=y[sl]
        pct=(rankdata(score,method='average')-.5)/size-.5
        d=summaries(score,label,{'temperature':score,'rank_percentile':pct},ranks[sl])
        first.append(min(ranks[sl][label>0]));positives.append(int(label.sum()))
        ties+=np.unique(score).size<len(score)
        for u,tag in enumerate(DIRS):
            for v,name in enumerate(OBJ):contributions[j,u,v]=d[tag,name]
    full=np.einsum('i,ijkl->jkl',mass,contributions)
    def frame(a):
        return {d:{o:dict(zip(('gradient','curvature','loss','finite_difference'),map(float,a[u,v]))) for v,o in enumerate(OBJ)} for u,d in enumerate(DIRS)}
    groups={}
    first=np.array(first)
    for tag,mask in [('1',first==1),('2-5',(first>=2)&(first<=5)),('6-10',(first>=6)&(first<=10)),
                     ('11-30',(first>=11)&(first<=30)),('31+',first>30)]:
        if not mask.any():continue
        # All rows use their unconditional mass; columns sum to full global gradients.
        v=np.einsum('i,ijkl->jkl',mass[mask],contributions[mask])
        groups[tag]=dict(feeds=int(mask.sum()),weight=float(mass[mask].sum()),temperature_gradient_contribution={k:float(v[0,j,0]) for j,k in enumerate(OBJ)})
    return dict(feeds=len(st),candidates=len(f),positives=int(np.sum(y)),ties_slates=int(ties),
                objective=frame(full),by_highest_positive=groups)


def exact_toy():
    # Model-correct categorical choice on exactly the same fixed nine-item slate under each outcome.
    b=np.array([1.8,1.,.7,.3,.15,0.,-.2,-.9,-1.5])
    n=len(b);p=softmax(b);y=np.eye(n,dtype='i4').ravel();feed=np.repeat(np.arange(n),n)
    result=data_block(feed,np.tile(np.arange(n),n),y,np.tile(b,n),p)
    def grad(scale):
        r=np.arange(1,n+1)
        acc=0.
        for idx,w in enumerate(p):
            one=np.zeros(n,'i4');one[idx]=1
            # Fixed exposure/outcome allocation and rank weights; only score scale changes.
            acc+=w*summaries(b*scale,one,{'probe':b},r)['probe','pair_as_coded'][0]
        return acc
    best=brentq(grad,-3.,3.)
    for key in DIRS:
        for obj in ('ce_per_feed','ce_gain_over_idcg','pair_fixed_denominator','pair_uniform'):
            assert abs(result['objective'][key][obj]['gradient'])<1e-12
    assert abs(result['objective']['temperature']['pair_as_coded']['gradient'])>.01
    result.update(data_generating_logits=b.tolist(),true_choice_probabilities=p.tolist(),optimal_pair_as_coded_logit_multiplier=float(best))
    return result


def optimal_scales(f,i,y,b):
    st,n=components(f);b=b.astype(float);rank=assess(b,f,i,y)['rank']
    k=np.add.reduceat(y,st).astype(int)
    ideal=np.r_[0.,np.cumsum(1/np.log2(np.arange(n.max())+2))][k]
    chosen_mean=np.add.reduceat(b*y,st)/k
    p=[];m=[];wg=[];static=[];unif=[]
    for j,size in zip(st,n):
        sl=slice(j,j+size);w=np.flatnonzero(y[sl]);l=np.flatnonzero(y[sl]==0)
        d=1/np.log2(rank[sl]+1.)
        z=np.abs(d[w,None]-d[l]).ravel()
        fixed=np.sort(d)[::-1]@(size-1-2*np.arange(size))
        p.extend((b[sl][w,None]-b[sl][l]).ravel());wg.extend(z/z.sum());static.extend(z/fixed)
        unif.extend(np.full(len(z),1/len(z)))
    diff=np.asarray(p)
    def ce(v):
        x=b*v
        e=np.exp(x-np.repeat(np.maximum.reduceat(x,st),n))
        return np.add.reduceat(e*b,st)/np.add.reduceat(e,st)-chosen_mean
    result={}
    for j,name in enumerate(OBJ):
        if j<2:
            weight=np.ones(len(k)) if j==0 else k/ideal
            grad=lambda v: weight@ce(v)
        else:
            weight=np.array((wg,static,unif)[j-2])
            grad=lambda v: weight@(-expit(-diff*v)*diff)
        result[name]=dict(optimal_logit_multiplier=float(brentq(grad,-8,8)),
                          gradient_at_original_per_unit_mass=float(grad(1.)/weight.sum()),
                          effective_weight_mass_per_slate=float(weight.sum()/len(st)))
    return result


def gradients_for_library(f,i,y,b,m,names,scale):
    from .library import gather
    _,signals,_,_=gather('val')
    s,l=components(f)
    rank=assess(b,f,i,y)['rank']; derivative={k:np.zeros(len(f)) for k in OBJ[:3]}
    for a,nn in zip(s,l):
        r=slice(a,a+nn); yy=y[r];v=b[r].astype(float);p=softmax(v);k=yy.sum()
        gain=np.sum(1/np.log2(np.arange(k)+2.));z=p-yy/k
        derivative[OBJ[0]][r]=z;derivative[OBJ[1]][r]=z*(k/gain)
        win=np.flatnonzero(yy);lose=np.flatnonzero(yy==0);d=1/np.log2(rank[r]+1.)
        wt=np.abs(d[win,None]-d[lose]);wt/=wt.sum()
        h=wt*expit(v[lose]-v[win,None])
        derivative[OBJ[2]][a+win]=-h.sum(1)
        derivative[OBJ[2]][a+lose]=h.sum(0)
    out={}
    for k in names:
        z=signals[k][m].astype(float)
        z-=np.repeat(np.add.reduceat(z,s)/l,l)
        x=np.arcsinh(z/scale[k]).astype('f4')
        out[k]={name:float(vec@x/len(s)) for name,vec in derivative.items()}
    return out


if __name__=='__main__':
    d,meta=inputs()
    with np.load(CROSS) as z:
        assert z['prior_hash'].item()==meta['prior_sha256']
        old=z['train_mask'];b=z['baseline'][old]
    f,i,y=[d[k][old] for k in ('f','i','y')]
    assert len(np.unique(f))==5006
    r=data_block(f,i,y,b)
    r['one_dimensional_fit']=optimal_scales(f,i,y,b)
    ex=exact_toy()
    stack=json.loads((HERE/'results.json').read_text())
    g=gradients_for_library(f,i,y,b,old,stack['names'],stack['source_scale'])
    receipt=dict(definition='Gradient dLoss/dbeta at scores b + beta*x. x=b for logit multiplier, or centered within-feed ascending percentile of b.',input_sha256=digest(CROSS),
                 full=r,toy=ex,individual_fixed_source_gradient=g)
    save(HERE/'objective_audit.json',receipt)
    for name,x in [('full5006',r),('model_correct_toy',ex)]:
        print(name,{k:round(a['gradient'],7) for k,a in x['objective']['temperature'].items()},flush=True)
