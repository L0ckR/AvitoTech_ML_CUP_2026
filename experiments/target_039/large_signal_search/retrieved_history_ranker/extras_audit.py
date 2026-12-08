"""Independent NumPy line-by-line feature reference and candidate-permutation checks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .extras import DIM, NAMES, dense_extra
from .history import load_shard
from ..sequential_transducer.batches import GPUBlock
from ..sequential_transducer.data import vectors

HERE=Path(__file__).resolve().parent


def unit(a):
    return F.normalize(torch.as_tensor(a).float(),dim=-1,eps=1e-8)


def reference(b,c,h,cs):
    b={k:v.cpu().numpy() for k,v in b.items()}
    c,h,cs=(a.cpu().numpy().astype('f8') for a in (c,h,cs))
    out=np.zeros(c.shape[:2]+(DIM,))
    for g in range(len(c)):
        cov=(~b['pad'][g]) & (b['idx'][g]>=0) & (np.linalg.norm(c[g],axis=-1)>0)
        hv=(~b['hpad'][g]) & (b['hidx'][g]>=0) & (np.linalg.norm(h[g],axis=-1)>0)
        hcat_ok=(~b['hpad'][g])&(b['hcat'][g]>=0)
        cat_ok=(~b['pad'][g])&(b['cat'][g]>=0)
        css=np.clip(cs[g],-1.,1.)
        history_width=css.shape[-1]
        cand=np.where(cov)[0]
        group=out[g]
        near_features=np.zeros((len(c[g]),4))
        u=b['user'][g].astype('f8')
        near_features[:,0]=c[g] @ (u/max(np.linalg.norm(u),1e-8))
        near_features[:,1:3]=b['x'][g][:,[0,3]]
        if hv[:8].any():
            near_features[cand,3]=css[cand,:8][:,hv[:8]].max(-1)
        for j in cand:
            others=cand[cand!=j]
            if not len(others):continue
            d=c[g,others]@c[g,j]
            near=others[d>=.95]
            group[j,0]=d.max()
            group[j,2]=(d>=.9).mean()
            group[j,3]=np.log1p(len(near))
            group[j,4]=(d>=.98).mean()
            if len(near):
                group[j,5:9]=near_features[j]-near_features[near].mean(0)
            same=(b['cat'][g][others]==b['cat'][g,j]) & (b['cat'][g,j]>=0)
            if same.any():group[j,9]=(d[same]>=.95).mean()
        win=np.zeros_like(css);soft=np.zeros_like(css);near=np.zeros_like(css)
        for e in np.where(hv)[0]:
            if not len(cand):continue
            sim=css[cand,e]
            tops=cand[sim==sim.max()]
            win[tops,e]=1/len(tops)
            w=np.exp(12*(sim-sim.max()));soft[cand,e]=w/w.sum()
            near[cand,e]=(sim>=sim.max()-.03)
        for k,end in enumerate([8,32,history_width]):
            used=np.where(hv[:end])[0]
            if len(used):
                group[:,10+3*k]=win[:,used].mean(1)
                group[:,11+3*k]=np.log1p(len(cand)*soft[:,used].mean(1))
                group[:,12+3*k]=near[:,used].mean(1)
        rec_cat=np.zeros(len(c[g]))
        def history_indices(mask,start,end):
            return np.where(mask[start:end])[0]+start
        newcat=history_indices(hcat_ok,0,8);oldcat=history_indices(hcat_ok,8,32)
        recent=history_indices(hv,0,8);old=history_indices(hv,8,32);older=history_indices(hv,32,None)
        for j in np.where(cat_ok)[0]:
            cc=b['cat'][g,j]
            if len(newcat):rec_cat[j]=np.mean(b['hcat'][g,newcat]==cc)
            if len(newcat) and len(oldcat):group[j,19]=rec_cat[j]-np.mean(b['hcat'][g,oldcat]==cc)
        if len(recent) and len(old):
            group[cand,20]=css[cand][:,recent].max(1)-css[cand][:,old].max(1)
        if len(recent) and len(older):group[:,23]=group[:,11]-np.log1p(len(cand)*soft[:,older].mean(1))
        def zcol(idx,value,good):
            if good.any():
                z=value[good]
                if z.var()>1e-9:group[good,idx]=np.clip((z-z.mean())/z.std(),-5,5)
        zcol(1,group[:,0],cov & (len(cand)>1))
        zcol(21,rec_cat,cat_ok & bool(len(newcat)))
        zcol(22,group[:,13],cov)
        group[b['pad'][g]]=0
    return out


def synthetic(history=44,width=9):
    rng=np.random.default_rng(659220)
    ng=4;dim=128
    raw=rng.normal(size=(ng,width,dim)).astype('f4')
    hv=rng.normal(size=(ng,history,dim)).astype('f4')
    idx=np.tile(np.arange(width),(ng,1))
    hidx=np.tile(np.arange(history),(ng,1))
    pad=np.arange(width)[None,:]>=np.array([width,max(1,width//2),1,0])[:,None]
    hpad=np.arange(history)[None,:]>=np.array([history,min(history,11),0,0])[:,None]
    cat=rng.integers(-1,5,(ng,width)); hcat=rng.integers(-1,5,(ng,history))
    if width>4:
        raw[0,1]=raw[0,0]
        raw[0,2]=raw[0,0]+.14*rng.normal(size=dim)
        idx[0,-1]=-1
        raw[0,-2]=0
        cat[0,:3]=1
    if history:
        hv[0,0]=raw[0,0]
        hv[0,1:4]=0
        hidx[0,-1]=-1
    x=rng.random((ng,width,5)).astype('f4')
    user=rng.normal(size=(ng,dim)).astype('f4');user[2:]=0
    b={k:torch.as_tensor(v) for k,v in dict(idx=idx,hidx=hidx,x=x,user=user,pad=pad,hpad=hpad,cat=cat,hcat=hcat).items()}
    c,h=unit(raw),unit(hv)
    return b,c,h,torch.bmm(c,h.transpose(1,2))


def real():
    sh=load_shard('val',0)
    rng=np.random.default_rng(57664)
    menus=np.unique(np.r_[rng.choice(len(sh),9,replace=False),np.argmin(sh.hlen),np.argmax(sh.hlen),np.argmin(sh.size)])
    b=GPUBlock(sh,'cpu').batch(menus)
    bank=vectors('val')
    def fetch(idx):
        a=bank[idx.numpy().clip(min=0)].copy()
        a[idx.numpy()<0]=0
        return unit(a)
    c,h=(fetch(b[k]) for k in ('idx','hidx'))
    return b,c,h,torch.bmm(c,h.transpose(1,2))


def compare(args, name, device='cpu'):
    batch,c,h,cs=args
    if device!='cpu':
        batch={k:v.to(device) for k,v in batch.items()}
        c,h,cs=[v.to(device) for v in (c,h,cs)]
    out=dense_extra(batch,c,h,cs)
    assert out.dtype==torch.float32 and out.shape==(*c.shape[:2],DIM)
    base=reference(batch,c,h,cs)
    np.testing.assert_allclose(out.cpu().numpy(),base,atol=7e-5,rtol=1e-5)
    rng=np.random.default_rng(511159)
    perm=torch.as_tensor(np.stack([rng.permutation(c.shape[1]) for _ in range(len(c))]),device=device)
    g=torch.arange(len(c),device=device)[:,None]
    fields={'x','pad','idx','cat','rank','target','pos','pos_cell'}
    perm_batch={k:(v[g,perm] if k in fields else v) for k,v in batch.items() if k!='pos_cell'}
    new=dense_extra(perm_batch,c[g,perm],h,cs[g,perm])
    torch.testing.assert_close(out[g,perm],new,atol=4e-5,rtol=1e-5)
    assert not out[batch['pad']].count_nonzero()
    # Extra future labels and permuted source positions must be immaterial.
    arbitrary=dict(batch,target=torch.randn(c.shape[:2]),pos=torch.randint(0,500,c.shape[:2]))
    assert torch.equal(out,dense_extra(arbitrary,c,h,cs))
    return dict(case=name,feeds=len(c),width=c.shape[1],history=h.shape[1],
                live_rows=int((~batch['pad']).sum()),
                max_numpy_error=float(np.max(abs(out.cpu().numpy()-base))),
                max_permutation_error=float((out[g,perm]-new).abs().max()),
                informative_columns=int((out.abs().sum((0,1))>1e-9).sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cuda',action='store_true')
    args=parser.parse_args()
    device='cuda' if args.cuda else 'cpu'
    torch.set_num_threads(2)
    cases=[compare(synthetic(),'ties_missing_and_padding',device),compare(synthetic(0),'no_history',device),
           compare(synthetic(3,1),'one_candidate',device),compare(real(),'canonical_val_shard_0',device)]
    result=dict(features=list(NAMES),dimension=DIM,device=device,cases=cases)
    filename='extras-audit-cuda.json' if args.cuda else 'extras-audit.json'
    (HERE/filename).write_text(json.dumps(result,indent=2)+'\n')
    print(cases,flush=True)

if __name__=='__main__': main()
