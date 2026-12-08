"""Exact normalization of a random positive pair; integrate out the unknown partner and positive count."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ..data import EDGES, WORK
from ....target_guided_updates.evaluate import components

HERE=Path(__file__).resolve().parent
# States are 2*edge_type + same_category. Types: 0 absent, 1 audience, 2 audience + own history.
STATE=np.array([[same,int(edge==1),int(edge==2)] for edge in range(3) for same in range(2)],dtype='f8')


def load_edges(feed,cat,rank_bin):
    arrays=[np.fromfile(WORK/f'val-{p}.bin',dtype=EDGES) for p in ('old','recent')]
    keys=np.concatenate([(e['i'].astype('i8')<<32)|e['j'].astype('i8') for e in arrays]); types=np.concatenate([1+(e['p']>0).astype('i1') for e in arrays]); order=np.argsort(keys);starts=np.r_[0,1+np.flatnonzero(np.diff(keys[order]))]
    unique=keys[order[starts]];i=(unique>>32).astype('i4');j=unique.astype('i4');types=np.maximum.reduceat(types[order],starts)
    assert np.all(i<j) and np.array_equal(feed[i],feed[j]); assert np.all((types==1)|(types==2))
    order=np.lexsort((np.random.default_rng(625193).random(len(feed)),rank_bin,cat,feed));end=np.r_[np.flatnonzero((np.diff(feed[order])!=0)|(np.diff(cat[order])!=0)|(np.diff(rank_bin[order])!=0)),len(order)-1];begin=np.r_[0,end[:-1]+1]
    nxt=np.roll(order,-1);nxt[end]=order[begin];perm=np.empty(len(feed),'i4');perm[order]=nxt
    assert np.array_equal(cat,cat[perm]) and np.array_equal(rank_bin,rank_bin[perm]) and np.array_equal(feed,feed[perm]); assert len(np.unique(perm))==len(perm)
    new_i=np.minimum(perm[i],perm[j]);new_j=np.maximum(perm[i],perm[j]); key=(new_i.astype('i8')<<32)|new_j.astype('i8');o=np.argsort(key);assert np.all(np.diff(key[o])>0)
    return {'real':(i,j,types),'shuffled':(new_i[o],new_j[o],types[o])},dict(edges=len(i),personal=int((types==2).sum()),changed_unordered_edge=int((key!=unique).sum()),overlap_unordered_edges=int(np.isin(key,unique).sum()))


class Slate:
    def __init__(self, feed, item, cat, base):
        self.start,self.size=components(feed);self.group=np.repeat(np.arange(len(self.start),dtype='i4'),self.size);self.cat=cat.astype('i4');self.length_bin=np.digitize(self.size,[51,120])
        self.groups=len(self.start);assert self.cat.min()>=0
        order=np.lexsort((item,-base,feed)); rank=np.empty(len(item),'i4');rank[order]=np.arange(len(item))-np.repeat(self.start,self.size);self.rank_bin=(5*rank//np.repeat(self.size,self.size)).clip(max=4)
        self.edges,self.stats=load_edges(feed,cat,self.rank_bin)
        self.cell=self.group*int(cat.max()+1)+self.cat
        self.q=np.exp(base.astype('f8')-np.repeat(np.maximum.reduceat(base,self.start),self.size)); self.q/=np.repeat(np.add.reduceat(self.q,self.start),self.size)

    def type_mass(self, v, name):
        """Unordered-pair mass by six mutually exclusive states, analytically including unlinked pairs."""
        total=np.add.reduceat(v,self.start);sq=np.add.reduceat(v*v,self.start)
        same=np.bincount(self.cell,weights=v)[self.cell]
        same_pairs=(np.add.reduceat(v*same,self.start)-sq)/2
        all_pairs=(total*total-sq)/2
        out=np.zeros((self.groups,6));out[:,0]=all_pairs-same_pairs;out[:,1]=same_pairs
        i,j,t=self.edges[name];z=v[i]*v[j];cat=(self.cat[i]==self.cat[j]).astype('i4');feature=t*2+cat
        add=np.bincount(6*self.group[i]+feature,weights=z,minlength=6*self.groups).reshape(-1,6)
        out[:,2:]=add[:,2:];out[:,0]-=add[:,2]+add[:,4];out[:,1]-=add[:,3]+add[:,5]
        assert out.min()>-1e-8;out=out.clip(0);np.testing.assert_allclose(out.sum(1),all_pairs,rtol=1e-7,atol=2e-10);return out

    def marginal(self,name,theta):
        """Mass of endpoint of a random pair; this computation has no observed labels or unknown K."""
        q=self.q; cat_boost=np.exp(theta[0]);group_q=np.bincount(self.cell,weights=q)[self.cell]
        m=q*((1-q)+(cat_boost-1)*(group_q-q))
        i,j,t=self.edges[name];edge=q[i]*q[j]*np.where(self.cat[i]==self.cat[j],cat_boost,1.)*np.expm1(theta[t]);m+=np.bincount(i,weights=edge,minlength=len(q))+np.bincount(j,weights=edge,minlength=len(q))
        assert m.min()>=-1e-12;m=m.clip(0);den=np.add.reduceat(m,self.start);m/=np.repeat(den,self.size)
        np.testing.assert_allclose(np.add.reduceat(m,self.start),1.,atol=2e-12);return m


def fit(pair_mass,counts,feed_mask,cols):
    mass=pair_mass[feed_mask];targets=counts[feed_mask];targets=targets/targets.sum(1)[:,None];design=STATE[:,cols]
    def loss(w):
        v=design@w; p=mass*np.exp(v);den=p.sum(1);expected=p/den[:,None]
        return np.log(den).sum()-(targets@v).sum()+.5*(w@w),((expected-targets).sum(0)@design)+w
    res=minimize(loss,np.zeros(len(cols)),jac=True,method='L-BFGS-B',options=dict(ftol=1e-15,gtol=1e-9,maxiter=200)); assert res.success and np.linalg.norm(res.jac)<1e-3,(res.message,res.jac)
    theta=np.zeros(3);theta[cols]=res.x;return theta


def mixture(sl,k,permitted,strict):
    # For known K this is the expected NDCG gain attached to a randomly drawn positive endpoint.
    k=k[permitted];length_bin=sl.length_bin[permitted]
    ideal=np.r_[0,np.cumsum(1/np.log2(np.arange(k.max())+2))];normal=np.divide(k,ideal[k],out=np.zeros(len(k)),where=k>0); eligible=(k==2) if strict else (k>=2)
    prior=np.zeros((3,2))
    for cell in range(3):
        m=length_bin==cell;prior[cell,0]=normal[m&~eligible].sum()/m.sum();prior[cell,1]=normal[m&eligible].sum()/m.sum()
    return prior


def predict(sl,prior,name,theta):
    mass=prior[sl.length_bin][sl.group];prob=mass[:,0]*sl.q+mass[:,1]*sl.marginal(name,theta)
    assert np.all(prob>0);return np.log(prob).astype('f4')


def replay(sl,name,theta,seed):
    rng=np.random.default_rng(seed);sample=rng.choice(np.flatnonzero(sl.size<90),16,replace=False)
    i,j,t=sl.edges[name];by=sl.group[i];m=sl.marginal(name,theta);q=sl.q;err=0.
    for g in sample:
        a=sl.start[g];n=sl.size[g];s=slice(a,a+n);c=sl.cat[s];typ=np.zeros((n,n),'i4');mask=by==g;left=i[mask]-a;right=j[mask]-a;typ[left,right]=typ[right,left]=t[mask]
        w=np.outer(q[s],q[s])*np.exp(theta[0]*(c[:,None]==c[None,:])+np.where(typ>0,theta[typ],0));np.fill_diagonal(w,0)
        endpoint=w.sum(1)/w.sum();err=max(err,float(abs(endpoint-m[s]).max()));np.testing.assert_allclose(endpoint,m[s],atol=2e-14,rtol=1e-12)
    return err
