"""Buyer-disjoint, sparse neighborhood ridge on unique exact historical actions."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.sparse import csr_matrix

from ..supervised_item_identity.trajectory_choice.data import load

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-conditional-item-graph')
RAW = Path('/tmp/avito-cross-category-audience')
PRIOR = Path('/tmp/avito-implicit-action-als')
BUYERS = Path('/tmp/avito-exact-validation-replay')
SETS = ('val','late-same','late-diff','late-same-near','late-diff-near')
K = 24
HEAD = 65536


def report(filename, obj):
    (HERE/filename).write_text(json.dumps(obj,indent=2)+'\n')


def lookup(x, keys):
    ix=np.searchsorted(keys,x).clip(0,len(keys)-1)
    return np.where(keys[ix]==x,ix,-1).astype('i4')


def lib():
    so=WORK/'solver.so'
    if not so.exists() or so.stat().st_mtime<(HERE/'solver.cpp').stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-march=native','-fPIC','-shared',str(HERE/'solver.cpp'),'-o',str(so)],check=True)
    obj=ct.CDLL(str(so))
    for name, types, n in [('fill',[ct.c_int64],4),('solve',[ct.c_int,ct.c_int],12),('score',[ct.c_int,ct.c_int],9)]:
        method=getattr(obj,name);method.argtypes=types+[ct.c_void_p]*n;method.restype=None
    return obj


def ptr(*arrays):
    assert all(a.flags.c_contiguous for a in arrays)
    return [a.ctypes.data for a in arrays]


def graph():
    WORK.mkdir(exist_ok=True)
    native=lib();cached=np.load(PRIOR/'graph.npz')
    head=cached['ids'][cached['head']]
    assert len(head)==HEAD and (np.diff(head)>0).all()
    off=cached['uoff'];col=cached['uit'];n_users=len(off)-1
    anchors=csr_matrix((np.ones(len(col),'i4'),col,off),shape=(n_users,HEAD))
    gram=(anchors.T.tocsr()@anchors).tocsr()
    gram.sort_indices()
    deg=gram.diagonal().astype('i4')
    print('Gram',n_users,len(col),gram.nnz,int(deg.min()),flush=True)
    pop=np.load(RAW/'counts.npy',mmap_mode='r')
    np.testing.assert_array_equal(deg,pop[head])
    users=np.load(BUYERS/'doc_uid.npy',mmap_mode='r')
    times=np.load(BUYERS/'doc_ts.npy',mmap_mode='r');requested=[];scope={}
    assert len(users)==n_users and len(np.unique(users))==len(users)
    for tag in SETS:
        d=load(tag);requested.append(np.unique(d['item']))
        assert (d['time']>times.max()).all() and not len(np.intersect1d(users,d['uid']))
        scope[tag]=dict(feeds=len(d['uid']),known_users=int(np.unique(d['uid'][d['uid']>0]).size),rows=len(d['item']),
                        uid_overlap=0,earliest=int(d['time'].min()))
    target=np.unique(np.concatenate(requested))
    target=target[(target>0)&(target<len(pop))]
    target=target[pop[target]>=3].astype('i4')
    degree=pop[target];selfindex=lookup(target,head)
    mapping=np.full(len(pop),-1,'i4')
    mapping[target]=np.arange(len(target),dtype='i4')
    target_off=np.r_[0,degree.cumsum()].astype('i4')
    docs=np.empty(int(target_off[-1]),'i4');temp=target_off[:-1].copy()
    edges=np.memmap(RAW/'edges.bin','i4','r').reshape(-1,2)
    native.fill(len(edges),*ptr(edges,mapping,temp,docs))
    np.testing.assert_array_equal(temp,target_off[1:]);del mapping
    targets=csr_matrix((np.ones(len(docs),'i4'),docs,target_off),shape=(len(target),n_users))
    joint=np.zeros((len(target),K),'f4');naive=np.zeros_like(joint)
    nb=np.full(joint.shape,-1,'i4')
    for i in range(0,len(target),2048):
        s=slice(i,i+2048);co=(targets[s]@anchors).tocsr()
        native.solve(co.shape[0],n_users,*ptr(degree[s],selfindex[s],co.indptr,co.indices,co.data,deg,gram.indptr,
                                              gram.indices,gram.data,nb[s],joint[s],naive[s]))
        if i%65536==0:print('solved',i,len(target),flush=True)
    assert np.isfinite(joint).all() and np.isfinite(naive).all() and not ((nb==selfindex[:,None])&(nb>=0)).any()
    np.savez(WORK/'ridge.npz',head=head,target=target,nb=nb,joint=joint,naive=naive,deg=deg,degree=degree)
    stats=dict(prior_buyers=n_users,prior_latest=int(times.max()),all_incidence_edges=len(edges),head=HEAD,
        head_edges=len(col),head_min_degree=int(deg.min()),gram_nonzero=gram.nnz,scope=scope,
        requested_ids=len(np.unique(np.concatenate(requested))),target_ids=len(target),target_edges=len(docs),
        nonzero_neighborhood=int((nb[:,0]>=0).sum()),selected_edges=int((nb>=0).sum()),negative_conditional=int((joint<0).sum()),
        max_neighbors=K,lambda_ridge=20.0,min_degree=3)
    report('graph.json',stats);print(stats,flush=True)


def matched(d,h):
    """Within dominant category, match unique feeds on history length and available anchors."""
    hist=d['history_cat'].astype('i4');mask=np.arange(128)<d['hlen'][:,None]
    cats=np.max(hist)+1
    idx=(np.arange(len(hist))[:,None]*cats+hist)[mask&(hist>=0)]
    count=np.bincount(idx,minlength=len(hist)*cats).reshape(-1,cats)
    dom=np.where(count.sum(1)>0,count.argmax(1),-1)
    num=(h>=0).sum(1);length=d['hlen'].astype('i4')
    rng=np.random.default_rng(61971)
    # Earliest or same-time foreign actual history. All item/category/length inputs
    # existed by the recipient time, even during the protected 5,006 calibration.
    groups={k:np.flatnonzero(dom==k) for k in np.unique(dom)}
    everybody=np.arange(len(dom));perm=np.full(len(dom),-1,'i4')
    days=d['time'];uid=d['uid']
    fallback=0
    for i in range(len(dom)):
        def eligible(indices):
            ok=(indices!=i)&(days[indices]<=days[i])&((uid[i]==0)|(uid[indices]!=uid[i]))
            return indices[ok]
        candidates=eligible(groups[dom[i]])
        if len(candidates)==0:
            candidates=eligible(everybody);fallback+=1
            if len(candidates)==0:continue
        distance=64*(num[candidates]-num[i])**2+((length[candidates]-length[i])/4)**2
        tied=candidates[distance==distance.min()]
        perm[i]=tied[rng.integers(len(tied))]
    valid=perm>=0
    assert np.all(perm[valid]!=everybody[valid]) and np.all(days[perm[valid]]<=days[valid])
    assert not ((uid[valid]>0)&(uid[valid]==uid[perm[valid]])).any()
    return perm,dict(buyers=len(perm),no_earlier_foreign_history=int((~valid).sum()),
        distinct_matched_recipients=len(np.unique(perm[valid])),future_history_count=0,
        main_category_retain=float((dom[valid]==dom[perm[valid]]).mean()),
        mean_absolute_history_length_difference=float(abs(length[valid]-length[perm[valid]]).mean()),
        mean_absolute_anchor_count_difference=float(abs(num[valid]-num[perm[valid]]).mean()),fallback_count=fallback)


def predict():
    model=np.load(WORK/'ridge.npz');head,target,nb,joint,naive=[model[k] for k in ('head','target','nb','joint','naive')]
    result={};native=lib()
    for name in SETS:
        d=load(name);h=lookup(d['history_id'],head);h[np.arange(128)>=d['hlen'][:,None]]=-1
        ix=lookup(d['item'],target);perm,meta=matched(d,h)
        ctx=d['ctx'];order=np.argsort(ctx,kind='stable').astype('i4');off=np.r_[0,np.bincount(ctx,minlength=len(h)).cumsum()].astype('i4')
        vals=np.zeros((len(ctx),6),'f4')
        native.score(len(h),HEAD,*ptr(off,order,ix,h,perm,nb,joint,naive,vals))
        assert np.isfinite(vals).all()
        np.save(WORK/(name+'.npy'),vals)
        np.save(WORK/(name+'-foreign.npy'),perm)
        result[name]={**meta,'n':len(ix),'id_seen':int((ix>=0).sum()),'with_known_anchor':int((vals[:,2]>0).sum()),'two_or_more':int((vals[:,2]>=2).sum())}
        print(name,result[name],flush=True)
    report('coverage.json',result)


if __name__=='__main__':graph();predict()
