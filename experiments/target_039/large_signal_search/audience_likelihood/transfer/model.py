"""Conditional D/E buyer assignment with same-category item counterfactuals."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...sequential_transducer.data import vectors
from ...supervised_item_identity.trajectory_choice.data import load
from ..extract import query_context
from ..stage import WORK as BASE, project, onefile

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-audience-transfer')
ARMS=('real','owner_sham','item_sham')
TAGS=('late-same','late-diff','late-same-near','late-diff-near','val')
SEED=42666
BATCH=2048
EPOCHS=2


def save(name,value):
    temp=HERE/(name+'.partial')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    os.replace(temp,HERE/name)


class Encoder(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.direct=nn.Linear(width,48,bias=False)
        self.layer=nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,48))
    def forward(self,x):
        return F.normalize(self.direct(x)+self.layer(x),dim=1)


class Model(nn.Module):
    def __init__(self):
        super().__init__();self.history=Encoder(32);self.item=Encoder(160)
    def buyer(self,raw):
        return self.history(F.normalize(raw.float(),dim=1))
    def listing(self,raw):
        vec=torch.cat([F.normalize(raw[:,:128].float(),dim=1),F.normalize(raw[:,128:].float(),dim=1)],dim=1)
        return self.item(vec)
    def assignment(self,d,e,j,k):
        h=self.buyer(torch.cat([d,e]));v=self.listing(torch.cat([j,k]));n=len(d)
        return 8*((h[:n]-h[n:])*(v[:n]-v[n:])).sum(1)


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError('The approved local RTX is unavailable')
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(SEED);return torch.device('cuda')


def deterministic_permutation(cat,item):
    rng=np.random.default_rng(SEED+12)
    order=np.lexsort((rng.random(len(item)),item,cat));p=np.empty(len(item),'i4')
    for idx in np.split(order,np.flatnonzero(np.diff(cat[order]))+1):
        p[idx]=np.roll(idx,len(idx)//2)
    keep=item[p]!=item
    return p,keep


def tensor(v,dev):
    return torch.from_numpy(np.ascontiguousarray(v)).to(dev)


def input_set(tag,dev):
    with np.load(WORK/(tag+'.npz')) as z:
        item=z['item'];ref=z['refitem'];cat=z['cat'];j=z['iidx'];k=z['refidx']
        assert np.all(item!=ref) and np.all(j>=0) and np.all(k>=0)
        index=np.unique(np.r_[j,k]);ji=np.searchsorted(index,j).astype('i4');ki=np.searchsorted(index,k).astype('i4')
        pc=onefile(BASE,'train-item')[index];raw=vectors('train')[index]
        np.testing.assert_array_equal(pc[ji],z['ivec']);np.testing.assert_array_equal(pc[ki],z['refvec'])
        d=onefile(BASE,'event-state')[z['d_event']];e=onefile(BASE,'donor-state')[z['e_doc']]
        assert (d!=0).any(1).all() and (e!=0).any(1).all()
    perm,keep=deterministic_permutation(cat,item)
    sign=np.where(np.random.default_rng(SEED+22).integers(0,2,len(j))>0,1,-1).astype('f4')
    return dict(d=tensor(d,dev),e=tensor(e,dev),v=tensor(np.column_stack((raw,pc)),dev),j=tensor(ji,dev),k=tensor(ki,dev),
                perm=tensor(perm,dev),keep=np.flatnonzero(keep),sign=tensor(sign,dev),n=len(j),item=item,ids=np.unique(item))


def contrast(data,ix,net,arm):
    which=data['perm'][ix] if arm=='item_sham' else ix
    value=net.assignment(data['d'][ix],data['e'][ix],data['v'][data['j'][which]],data['v'][data['k'][which]])
    sign=data['sign'][ix] if arm=='owner_sham' else 1.
    return value*sign


def summarize(margin):
    return dict(n=len(margin),mean_margin=float(margin.mean()),mean_logloss=float(np.logaddexp(0,-margin).mean()),
                half_tie_accuracy=float(((margin>0)+.5*(margin==0)).mean()),ties=int((margin==0).sum()))


def cal_mean(net,data):
    rng=np.random.default_rng(SEED+55);ix=rng.choice(data['keep'],min(32768,len(data['keep'])),replace=False)
    parts=[]
    for ix0 in np.array_split(ix,16):
        b=tensor(ix0,data['d'].device)
        parts.append(net.buyer(torch.cat([data['d'][b],data['e'][b]])).mean(0))
    return torch.stack(parts).mean(0)


def held(net,mean,data):
    accum={k:[] for k in ('conditional','foreign_items','case_vs_display','raw_cosine','raw_case_vs_display')}
    for ix0 in np.array_split(data['keep'],max(1,math.ceil(len(data['keep'])/4096))):
        ix=tensor(ix0,data['d'].device);d,e=data['d'][ix],data['e'][ix]
        rp=data['perm'][ix];j,k=data['v'][data['j'][ix]],data['v'][data['k'][ix]]
        j0,k0=data['v'][data['j'][rp]],data['v'][data['k'][rp]]
        a=net.buyer(d)-net.buyer(e)
        da=F.normalize(d.float(),dim=1)-F.normalize(e.float(),dim=1)
        vj,vk=net.listing(j),net.listing(k)
        cj,ck=F.normalize(j[:,128:].float(),dim=1),F.normalize(k[:,128:].float(),dim=1)
        scores=dict(conditional=8*(a*(vj-vk)).sum(1),foreign_items=8*(a*(net.listing(j0)-net.listing(k0))).sum(1),
                    case_vs_display=8*(a*vj).sum(1),raw_cosine=(da*(cj-ck)).sum(1),raw_case_vs_display=(da*cj).sum(1))
        for k,m in scores.items():accum[k].append(m.cpu().numpy())
    return {k:summarize(np.concatenate(v)) for k,v in accum.items()}


def train():
    dev=setup();data=input_set('train',dev);hold=input_set('hold',dev)
    assert not np.intersect1d(data['ids'],hold['ids']).size
    out={}
    for arm in ARMS:
        torch.manual_seed(SEED);net=Model().to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.005)
        traces=[];beg=time.monotonic()
        for epoch in range(EPOCHS):
            ordered=np.random.default_rng(SEED+epoch).permutation(data['keep'])
            losses=[];acc=[];net.train()
            for b0 in range(0,len(ordered),BATCH):
                ix=tensor(ordered[b0:b0+BATCH],dev)
                if len(ix)==1:continue
                frac=(epoch+b0/len(ordered))/EPOCHS
                opt.param_groups[0]['lr']=.0002+.0005*.5*(1+math.cos(math.pi*frac))
                delta=contrast(data,ix,net,arm);loss=F.softplus(-delta).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                losses.append(loss.detach());acc.append((delta.detach()>0).float().mean())
            tr=dict(epoch=epoch+1,steps=len(acc),rows=len(ordered),mean_batch_loss=torch.stack(losses).mean().item(),
                    batch_accuracy=torch.stack(acc).mean().item())
            traces.append(tr);print(arm,tr,flush=True)
        net.eval()
        with torch.inference_mode():mean=cal_mean(net,data);holdres=held(net,mean,hold)
        torch.save(dict(model=net.state_dict(),mean=mean.cpu(),seed=SEED),WORK/(arm+'.pt'))
        out[arm]=dict(fit=traces,hold=holdres,elapsed=time.monotonic()-beg)
        print('held',arm,holdres['conditional'],flush=True)
    save('training.json',dict(seed=SEED,train_rows=data['n'],used_train=len(data['keep']),train_ids=len(data['ids']),
           held_rows=hold['n'],used_hold=len(hold['keep']),held_ids=len(hold['ids']),device=torch.cuda.get_device_name(dev),arms=out))


def query_data(tag):
    z=load(tag);split='val' if tag=='val' else 'train'
    hpath=WORK/(tag+'-real-context.npy')
    if not hpath.exists():
        _,h,_,_=query_context(split,z['feed_key'])
        np.save(hpath,h)
    context=np.load(hpath,mmap_mode='r')
    assert len(context)==len(z['feed_key'])
    pcpath=WORK/(tag+'-item-pc.npy')
    if not pcpath.exists():
        basis=np.load(BASE/'pca.npz');out=np.lib.format.open_memmap(pcpath,'w+','i1',shape=(len(z['cvec']),32))
        for i in range(0,len(out),65536):
            sl=slice(i,i+65536);out[sl]=project(z['cvec'][sl],basis['im'],basis['ia'])
        out.flush();del out
    return z,context,np.load(pcpath,mmap_mode='r')


def predict(arms):
    dev=setup()
    torch.backends.cuda.matmul.allow_tf32=False
    nets={}
    for arm in arms:
        chk=torch.load(WORK/(arm+'.pt'),map_location=dev,weights_only=True)
        net=Model().to(dev);net.load_state_dict(chk['model']);net.eval();nets[arm]=(net,chk['mean'].to(dev))
    for tag in TAGS:
        z,h,pc=query_data(tag);h=tensor(h.copy(),dev)
        outputs={a:np.empty(len(pc),'f4') for a in (*arms,'cosine')}
        with torch.inference_mode():
            allh={a:net.buyer(h)-mean for a,(net,mean) in nets.items()}
            for i in range(0,len(pc),32768):
                sl=slice(i,i+32768);j=tensor(np.column_stack((z['cvec'][sl],pc[sl])),dev);ctx=tensor(z['ctx'][sl].copy(),dev)
                mask=((j!=0).any(1)&(h[ctx]!=0).any(1)).float()
                for arm,(net,_) in nets.items():
                    outputs[arm][sl]=(8*(allh[arm][ctx]*net.listing(j)).sum(1)*mask).cpu().numpy()
                outputs['cosine'][sl]=((F.normalize(h[ctx].float(),dim=1)*F.normalize(j[:,128:].float(),dim=1)).sum(1)*mask).cpu().numpy()
        for a,v in outputs.items():
            assert np.isfinite(v).all();np.save(WORK/(tag+'-'+a+'.npy'),v)
        print('scored',tag,len(pc),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('train','predict'));parser.add_argument('--arms',nargs='+',default=ARMS)
    args=parser.parse_args()
    if args.mode=='train':train()
    else:
        predict(args.arms)
        if 'real' in args.arms:
            from .intervention import main
            main()
