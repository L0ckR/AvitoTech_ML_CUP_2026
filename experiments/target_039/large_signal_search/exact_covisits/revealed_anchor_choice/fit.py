"""Target-residual preference directions learned separately for exact historical listing IDs."""
import ctypes
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.special import expit

from ...episode_return.train import Codebook
from ...market.graph import RAW_TRAIN,unit
from ...sequential_transducer.data import ROOT as STAGE,vectors
from ...supervised_item_identity.trajectory_choice.data import WORK as TRAJ,load

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-revealed-anchor-choice')
PAIRS=TRAJ.parent
CUT=1789689600
WIDTH=128
SLOTS=32
SETS=('early-same','early-diff','late-same','late-same-near','late-diff','late-diff-near','val')
ARMS=('real','permuted','flip')


def read(path,name):
    return np.load(path/(name+'.npy'),mmap_mode='r')


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def report(name,val):
    path=HERE/name;tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(val,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def h(values):
    x=np.asarray(values,dtype='u8')
    x=(x^(x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return x^(x>>np.uint64(31))


def cal(ids):
    return h(np.asarray(ids,dtype='u8')^np.uint64(73173))%5==0


def groups(name,z):
    if name.startswith('early'):
        ids=z['roster'][:,4:]
        return cal(ids).all(1)
    return None


def training_anchors(by_feed):
    # Build support using only the 512 source shards and eligible distinct buyers.
    counts=[]
    for part in range(512):
        folder=STAGE/'train'/f'{part:03d}'
        fk=read(folder,'feed')
        use=(fk<len(by_feed))&(by_feed[fk.clip(max=len(by_feed)-1)]>=0)
        hist=np.sort(read(folder,'hid')[use,:SLOTS],axis=1)
        active=(hist>0)&np.c_[np.ones(len(hist),bool),hist[:,1:]!=hist[:,:-1]]
        counts.append(np.unique(hist[active],return_counts=True))
    density=np.zeros(max(int(k.max(initial=0)) for k,_ in counts)+1,'i4')
    for k,v in counts:density[k]+=v
    return np.flatnonzero(density>=2).astype('i4'),int((density>0).sum()),int(density.sum())


def donor_rows():
    d={k:read(PAIRS,k) for k in ('ctx','uid','time','pidx','nidx','feed','pos','neg')}
    c=d['ctx']
    rows=np.flatnonzero((d['time'][c]<CUT)&~cal(d['uid'][c])&(d['pidx']>=0)&(d['nidx']>=0)).astype('i4')
    lo=np.minimum(d['pos'][rows],d['neg'][rows]).astype('u8')
    hi=np.maximum(d['pos'][rows],d['neg'][rows]).astype('u8')
    key=h(lo<<np.uint64(32)|hi)^h(d['feed'][c[rows]])
    user=d['uid'][c[rows]]
    ordered=np.lexsort((rows,key,user)); unique=np.r_[True,np.diff(user[ordered])!=0]
    keep=np.sort(rows[ordered[unique]])
    return keep,d


def collect_native():
    cpp=HERE/'aggregate.cpp';lib=WORK/('aggregate-'+digest(cpp)[:12]+'.so')
    if not lib.exists():
        subprocess.run(['g++','-O3','-march=native','-shared','-fPIC',str(cpp),'-o',str(lib)],check=True)
    f=ctypes.CDLL(str(lib)).collect
    f.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*11
    return f


def offset_residual(rows,d):
    # Fit the common logistic terms and regularized item intercepts on donor IDs only.
    cov=read(PAIRS,'nuisance')[rows].astype('f8')
    ids=np.unique(np.r_[d['pos'][rows],d['neg'][rows]])
    pos=np.searchsorted(ids,d['pos'][rows]);neg=np.searchsorted(ids,d['neg'][rows])
    bias=np.zeros(len(ids));theta=np.zeros(cov.shape[1]);eye=np.eye(len(theta))
    for _ in range(14):
        r=expit(-(cov@theta+bias[pos]-bias[neg]));q=r*(1-r)
        grad=4*bias-np.bincount(pos,r,len(ids))+np.bincount(neg,r,len(ids))
        diag=4+np.bincount(pos,q,len(ids))+np.bincount(neg,q,len(ids))
        bias-=.75*grad/diag
        r=expit(-(cov@theta+bias[pos]-bias[neg]));q=r*(1-r)
        theta+=.8*np.linalg.solve(cov.T@(q[:,None]*cov)+eye,cov.T@r-theta)
    residual=np.zeros(len(d['pos']),'f4')
    residual[rows]=expit(-(cov@theta+bias[pos]-bias[neg]))
    return residual,theta


def build():
    WORK.mkdir(exist_ok=True)
    rows,d=donor_rows();ctx=d['ctx'][rows];uid=d['uid'][ctx]
    by_feed=np.full(int(d['feed'].max())+1,-1,'i4');by_feed[d['feed'][ctx]]=rows
    ids,all_anchors,all_links=training_anchors(by_feed)
    lookup=np.full(int(ids[-1])+1,-1,'i4');lookup[ids]=np.arange(len(ids),dtype='i4')
    real=np.zeros((len(ids),WIDTH),'f4');flip=np.zeros_like(real);degree=np.zeros(len(ids),'i4')
    category=np.full(len(ids),-1,'i1');embedding=np.full(len(ids),-1,'i4')
    assert len(np.unique(uid))==len(rows)
    np.save(WORK/'donor-rows.npy',rows)
    book=Codebook(RAW_TRAIN)
    residual,theta=offset_residual(rows,d)
    np.save(WORK/'donor-residual.npy',residual[rows])
    bank=vectors('train');dll=collect_native()
    valid_owners=0;started=time.monotonic()
    for part in range(512):
        folder=STAGE/'train'/f'{part:03d}'
        fk=read(folder,'feed');r=by_feed[fk.clip(max=len(by_feed)-1)]
        hit=(fk<len(by_feed))&(r>=0)
        loc=np.flatnonzero(hit);r=r[loc]
        if not len(r):continue
        p=bank[d['pidx'][r]].astype('f4');n=bank[d['nidx'][r]].astype('f4')
        ok=(p!=0).any(1)&(n!=0).any(1);loc=loc[ok];r=r[ok]
        delta=unit(p[ok])-unit(n[ok])
        delta=(delta*residual[r,None]).astype('f4')
        signs=np.where((h(d['uid'][d['ctx'][r]]^34491)&1)!=0,1,-1).astype('i1')
        hist=[np.ascontiguousarray(read(folder,k)[loc]) for k in ('hid','hcat','hidx')]
        arrays=[lookup,*hist,delta,signs,degree,category,embedding,real,flip]
        assert all(a.flags.c_contiguous for a in arrays)
        dll(len(r),SLOTS,WIDTH,int(ids[-1]),*[a.ctypes.data for a in arrays])
        valid_owners+=len(r)
        if (part+1)%128==0:print('bank',part+1,valid_owners,round(time.monotonic()-started,1),flush=True)
    keep=degree>=2
    if keep.all():
        anchor=ids;count=degree
    else:
        real=real[keep];flip=flip[keep];anchor=ids[keep];category=category[keep];count=degree[keep];embedding=embedding[keep]
    matched=book.nodes(embedding,category)
    # Missing codes remain separate within each market category.
    topic=(category.astype('i4')+1)*65+np.where(matched>=0,matched%64+1,0)
    band=np.minimum(np.floor(np.log2(count)).astype('i4'),12)
    cell=(topic*13+band).astype('i4')
    perm=np.arange(len(anchor),dtype='i4')
    rng=np.random.default_rng(97753)
    order=np.argsort(cell,kind='stable')
    starts=np.r_[0,1+np.flatnonzero(np.diff(cell[order])!=0)]
    for ids_in in np.split(order,starts[1:]):
        if len(ids_in)==1:
            real[ids_in]=0;flip[ids_in]=0;continue
        # Remove the common direction for category, semantic topic and empirical evidence.
        for x in (real,flip):
            total=x[ids_in].sum(0,dtype='f8');mass=count[ids_in].sum()
            other=(total[None,:]-x[ids_in])/(mass-count[ids_in,None])
            x[ids_in]=(x[ids_in]-count[ids_in,None]*other)/(count[ids_in,None]+16)
        v=rng.permutation(ids_in)
        perm[v]=np.roll(v,1)
    np.savez(WORK/'bank-index.npz',anchor=anchor,count=count,topic=topic,cell=cell,perm=perm)
    np.save(WORK/'real.npy',real);np.save(WORK/'flip.npy',flip)
    report('bank.json',dict(fit_cutoff=CUT,rows_before_zero_vector_filter=len(rows),donor_buyers=valid_owners,
           donor_rows_sha256=digest(WORK/'donor-rows.npy'),universe='all historical listings of training donors',anchors_with_one_or_more_donors=all_anchors,all_donor_anchor_links=all_links,
           anchors_with_two_or_more_donors=len(anchor),donor_anchor_links=degree.sum().item(),changed_permutation=int((perm!=np.arange(len(perm))).sum()),
           maximum_donors_per_anchor=int(count.max()),fit_timestamps=[int(d['time'][ctx].min()),int(d['time'][ctx].max())],
           nuisance_refit_only_on_selected_donors=True,nuisance_coefficients=theta.tolist(),
           cells=len(starts),vector_dimension=WIDTH,history_slots=SLOTS,shrink=16,run_seconds=time.monotonic()-started))
    print('done bank',len(anchor),flush=True)


def score(name):
    z=load(name);early_mask=groups(name,z)
    selected=(np.flatnonzero(np.repeat(early_mask,4)) if early_mask is not None else np.arange(len(z['item'])))
    ctx,inv=np.unique(z['ctx'][selected],return_inverse=True)
    with np.load(WORK/'bank-index.npz') as ix:
        ids=ix['anchor'];perm=ix['perm']
    matrices=[read(WORK,'real'),read(WORK,'flip')]
    profile=np.zeros((len(ctx),len(ARMS),WIDTH),'f4');covered=np.zeros(len(ctx),'i2')
    for first in range(0,len(ctx),512):
        sl=slice(first,first+512);hist=z['history_id'][ctx[sl],:SLOTS].copy()
        hist.sort(axis=1)
        active=(hist>0)&np.c_[np.ones(len(hist),bool),hist[:,1:]!=hist[:,:-1]]
        a=np.searchsorted(ids,hist).clip(max=len(ids)-1)
        OK=(ids[a]==hist)&active;den=active.sum(1).clip(1)
        covered[sl]=OK.sum(1)
        for j,(matrix,gather) in enumerate(((matrices[0],a),(matrices[0],perm[a]),(matrices[1],a))):
            profile[sl,j]=np.einsum('nhd,nh->nd',matrix[gather],OK,dtype='f4')/den[:,None]
    vals=np.zeros((len(inv),3),'f4')
    for first in range(0,len(inv),4096):
        sl=slice(first,first+4096);v=unit(z['cvec'][selected[sl]].astype('f4'))
        vals[sl]=np.einsum('nd,nad->na',v,profile[inv[sl]])
    assert np.isfinite(vals).all()
    np.savez(WORK/(name+'.npz'),rows=selected,values=vals,coverage=covered[inv])
    print('scores',name,len(vals),float((covered>0).mean()),flush=True)


if __name__=='__main__':
    build()
    for name in SETS:score(name)
