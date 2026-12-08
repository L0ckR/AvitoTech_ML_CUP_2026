"""Per-anchor numeric preference effects from actual within-feed donor choices."""
import ctypes
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..fit import (ARMS,HERE as PARENT,WORK as BANK,PAIRS,SETS,STAGE,SLOTS,digest,h,load,groups,read)

HERE=Path(__file__).resolve().parent
WORK=BANK/'attributes'
NUM=20
CATS=64
RHO=.08


def report(path,doc):
    out=HERE/path;tmp=out.with_suffix('.partial')
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n');os.replace(tmp,out)


def attributes(raw,pct):
    r=np.asarray(raw,'f4')-.5
    p=np.asarray(pct,'f4')-.5
    return np.concatenate((r,p,r*r,p*p),axis=1)


def source_map():
    rows=np.load(BANK/'donor-rows.npy')
    ctx=read(PAIRS,'ctx')[rows];feed=read(PAIRS,'feed')[ctx]
    index=np.full(int(feed.max())+1,-1,'i4');index[feed]=np.arange(len(feed),dtype='i4')
    return rows,index


def members(folder,index):
    f=read(folder,'feed');i=index[f.clip(max=len(index)-1)]
    where=np.flatnonzero((f<len(index))&(i>=0))
    return where,i[where]


def build_pairs():
    rows,index=source_map()
    pos=read(PAIRS,'pos')[rows];neg=read(PAIRS,'neg')[rows]
    c=read(PAIRS,'cat')[rows]
    p0=np.empty((len(rows),NUM),'f4');p1=np.empty_like(p0);filled=np.zeros(len(rows),bool)
    ip=read(PAIRS,'ipos')[rows];jn=read(PAIRS,'ineg')[rows]
    for part in range(512):
        folder=STAGE/'train'/f'{part:03d}'
        where,order=members(folder,index);n=read(folder,'size')[where]
        if not len(where):continue
        offset=read(folder,'offset')[where]
        group=np.repeat(np.arange(len(where)),n)
        selected=(np.repeat(offset-np.r_[0,n.cumsum()[:-1]],n)+np.arange(len(group))).astype('i4')
        ids=read(folder,'iid');key=(group.astype('u8')<<np.uint64(32))|ids[selected].astype('u8')
        ix=np.argsort(key);sk=key[ix]
        g=np.arange(len(where),dtype='u8')<<np.uint64(32)
        for tgt,item,position,ispos in ((p0,pos,ip,1),(p1,neg,jn,0)):
            k=g|item[order].astype('u8');at=np.searchsorted(sk,k)
            np.testing.assert_array_equal(sk[at],k)
            picked=selected[ix[at]]
            np.testing.assert_array_equal(read(folder,'cat')[picked],c[order])
            np.testing.assert_array_equal(read(folder,'target')[picked],ispos)
            np.testing.assert_array_equal(read(folder,'pos')[picked],position[order])
            x=read(folder,'x')[picked]
            pct=read(folder,'rank2')[picked].astype('f4')/(2*n[:,None])
            tgt[order]=attributes(x,pct)
        filled[order]=True
    assert filled.all() and np.isfinite(p0).all() and np.isfinite(p1).all()
    np.savez(WORK/'pair-data.npz',phi0=p0,phi1=p1,c=c)
    return p0,p1,c


def response(p0,p1,cat,rows):
    ids=np.unique(np.r_[read(PAIRS,'pos')[rows],read(PAIRS,'neg')[rows]])
    pos=np.searchsorted(ids,read(PAIRS,'pos')[rows]);neg=np.searchsorted(ids,read(PAIRS,'neg')[rows])
    dx=p0.astype('f8')-p1
    xx=np.concatenate((dx,read(PAIRS,'nuisance')[rows,5:]),axis=1)
    scale=np.sqrt(np.mean(xx*xx,axis=0)).clip(.01);xx/=scale
    intercept=np.zeros(len(ids));t=np.zeros(xx.shape[1]);regularized=16*np.eye(len(t))
    for _ in range(15):
        r=expit(-(xx@t+intercept[pos]-intercept[neg]));q=r*(1-r)
        grad=4*intercept-np.bincount(pos,r,len(ids))+np.bincount(neg,r,len(ids))
        diag=4+np.bincount(pos,q,len(ids))+np.bincount(neg,q,len(ids))
        intercept-=.75*grad/diag
        r=expit(-(xx@t+intercept[pos]-intercept[neg]));q=r*(1-r)
        t+=.8*np.linalg.solve(xx.T@(q[:,None]*xx)+regularized,xx.T@r-regularized@t)
    r=expit(-(xx@t+intercept[pos]-intercept[neg]));q=r*(1-r)
    # Average per-observation Fisher and restore the prior along rarely varied axes.
    fisher=xx[:,:NUM].T@(q[:,None]*xx[:,:NUM])/len(r)
    whiten=np.linalg.inv(fisher+RHO*np.eye(NUM))
    update=(r[:,None]*(xx[:,:NUM]@whiten)).astype('f4')
    sums=np.zeros((CATS,NUM))
    np.add.at(sums,cat,p0.astype('f8')+p1)
    means=sums/(2*np.bincount(cat,minlength=CATS)[:,None]).clip(1)
    np.savez(WORK/'transform.npz',scale=scale[:NUM],means=means,fisher=fisher,whiten=whiten,
             nuisance=t/scale,residual=r.astype('f4'))
    return update


def native():
    src=HERE/'collect.cpp';so=WORK/('collect-'+digest(src)[:12]+'.so')
    if not so.exists():subprocess.run(['g++','-shared','-O3','-march=native','-fPIC',str(src),'-o',str(so)],check=True)
    fun=ctypes.CDLL(str(so)).aggregate;fun.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*9
    return fun


def train():
    WORK.mkdir(exist_ok=True)
    p0,p1,cat=build_pairs();rows,index=source_map()
    update=response(p0,p1,cat,rows)
    with np.load(BANK/'bank-index.npz') as ix:
        anchor=ix['anchor'];topic=ix['topic'];nall=ix['count']
    N=len(anchor)
    lookup=np.full(int(anchor[-1])+1,-1,'i4');lookup[anchor]=np.arange(N,dtype='i4')
    out=np.zeros((N,2,NUM),'f4');flipped=np.zeros_like(out);count=np.zeros((N,2),'i4')
    uid=read(PAIRS,'uid')[read(PAIRS,'ctx')[rows]];orientation=np.where((h(uid^34491)&1)!=0,1,-1).astype('i1')
    fn=native()
    for part in range(512):
        folder=STAGE/'train'/f'{part:03d}';where,order=members(folder,index)
        hcat=np.ascontiguousarray(read(folder,'hcat')[where,:SLOTS]);hid=np.ascontiguousarray(read(folder,'hid')[where,:SLOTS])
        args=[lookup,hid,hcat,cat[order],update[order],orientation[order],count,out,flipped]
        assert all(a.flags.c_contiguous for a in args)
        fn(len(order),len(lookup)-1,*[a.ctypes.data for a in args])
    np.testing.assert_array_equal(count[:,0],nall)
    def band(n):
        return np.minimum(12,np.floor(np.log2(n.clip(1))).astype('i4'))
    cell=(topic*13+band(nall))*13+band(count[:,1])
    order=np.argsort(cell,kind='stable')
    starts=np.r_[0,1+np.flatnonzero(np.diff(cell[order]))]
    perm=np.arange(N,dtype='i4');rng=np.random.default_rng(62391)
    for same in np.split(order,starts[1:]):
        shuffle=rng.permutation(same);perm[shuffle]=np.roll(shuffle,1)
        for k in range(2):
            ns=count[same,k];use=ns>=2
            out[same[~use],k]=0;flipped[same[~use],k]=0
            group=same[use];ns=ns[use].astype('f8')
            if len(group)<2:
                out[group,k]=0;flipped[group,k]=0;continue
            for arr in (out,flipped):
                sums=arr[group,k].astype('f8');prior=(sums.sum(0)-sums)/(ns.sum()-ns[:,None])
                arr[group,k]=(sums-ns[:,None]*prior)/(ns[:,None]+16)
    np.savez(WORK/'index.npz',anchor=anchor,count=count,cell=cell,perm=perm)
    np.save(WORK/'real.npy',out);np.save(WORK/'flip.npy',flipped)
    report('bank.json',dict(donors=len(rows),anchors=N,matched_category_donor_links=int(count[:,1].sum()),
            anchors_with_two_same_category_donors=int((count[:,1]>=2).sum()),cells=len(starts),
            flipped_buyers=int((orientation<0).sum()),permuted_anchors=int((perm!=np.arange(N)).sum()),
            numerical_basis=['raw_minus_half','full_slate_rank_minus_half','centered_raw_squared','centered_rank_squared'],
            nuisance_covariates=26,nuisance_intercept_ridge=4,nuisance_shared_ridge=16,fisher_ridge=RHO,anchor_shrink=16,
            max_abs_diff_all_donor_support=0,index_sha256=digest(WORK/'index.npz'),
            transform_sha256=digest(WORK/'transform.npz'),donor_pairs_sha256=digest(WORK/'pair-data.npz')))
    print('BANK',len(rows),N,int((count[:,1]>=2).sum()),flush=True)


def score(name):
    z=load(name);keep=groups(name,z)
    rows=np.flatnonzero(np.repeat(keep,4)) if keep is not None else np.arange(len(z['item']))
    f,inv=np.unique(z['ctx'][rows],return_inverse=True);inv=inv.astype('i4')
    order=np.argsort(inv,kind='stable');offset=np.r_[0,np.bincount(inv).cumsum()]
    with np.load(WORK/'index.npz') as ix:anchor=ix['anchor'];perm=ix['perm'];counts=ix['count']
    with np.load(WORK/'transform.npz') as t:means=t['means'];scale=t['scale']
    real=read(WORK,'real');flip=read(WORK,'flip');result=np.zeros((len(rows),3,2),'f4')
    coverage=np.zeros((len(rows),2),'u1')
    for first in range(0,len(f),256):
        ff=f[first:first+256];n=len(ff);h=z['history_id'][ff,:SLOTS]
        sort=np.argsort(h,axis=1,kind='stable');hh=np.take_along_axis(h,sort,axis=1)
        cc=np.take_along_axis(z['history_cat'][ff,:SLOTS],sort,axis=1).clip(0,CATS-1)
        ok=(hh>0)&np.c_[np.ones(n,bool),hh[:,1:]!=hh[:,:-1]];q=np.broadcast_to(np.arange(n)[:,None],hh.shape)
        a=np.searchsorted(anchor,hh).clip(max=len(anchor)-1);seen=(anchor[a]==hh)&ok
        ix=a[seen];owner=q[seen];attrcat=cc[seen]
        den=ok.sum(1).clip(1).astype('f4')
        den2=4+np.bincount((q*CATS+cc)[ok],minlength=n*CATS).reshape(n,CATS).astype('f4')
        oo=order[offset[first]:offset[first+n]];rr=rows[oo];owner_out=inv[oo]-first;cat=z['cat'][rr].clip(0,CATS-1)
        feat=((attributes(z['x'][rr],z['rank'][rr])-means[cat])/scale).astype('f4')
        coverage[oo,0]=seen.sum(1)[owner_out]
        coverage[oo,1]=np.bincount((owner*CATS+attrcat)[counts[ix,1]>=2],minlength=n*CATS).reshape(n,CATS)[owner_out,cat]
        for j,(matrix,key) in enumerate(((real,ix),(real,perm[ix]),(flip,ix))):
            allp=np.zeros((n,NUM),'f4');samep=np.zeros((n,CATS,NUM),'f4')
            v=matrix[key]
            np.add.at(allp,owner,v[:,0]);np.add.at(samep,(owner,attrcat),v[:,1])
            result[oo,j,0]=np.einsum('ij,ij->i',allp[owner_out],feat)/den[owner_out]
            result[oo,j,1]=np.einsum('ij,ij->i',samep[owner_out,cat],feat)/den2[owner_out,cat]
    assert np.isfinite(result).all()
    np.savez(WORK/(name+'.npz'),rows=rows,values=result,coverage=coverage)
    print(name,len(rows),(coverage>0).mean(0).tolist(),flush=True)


if __name__=='__main__':
    train()
    for n in SETS:score(n)
