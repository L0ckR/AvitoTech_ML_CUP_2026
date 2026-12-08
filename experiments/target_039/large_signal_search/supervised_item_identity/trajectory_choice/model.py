"""Source-trained temporal choice models on opposite choices of the exact same items."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from ..crossed_categories.numeric_transfer.fit import nuisance
from .data import WORK, filehash, load

HERE = Path(__file__).resolve().parent
SEED = 42
MAIN_SHUFFLE = 57001
INTERVENTIONS = [57011, 57013, 57017, 57019]
TRAIN_SHUFFLES = [67101, 67102, 67103, 67104]
ARMS = ('real', 'sham', 'bag')
OUTPUTS = (*ARMS, 'real_order_sham4', 'sham_order_sham4', 'sham_real_order')
EARLY = ('early-same', 'early-diff')
LATE = ('late-same', 'late-same-near', 'late-diff', 'late-diff-near')
BATCH = 256
ROWS_PER_PREDICTION = 1536
FIELDS = ('cos', 'match', 'ctx', 'hlen', 'history_type', 'history_source', 'feed_key')


def record(path, contents):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(contents, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def protocol():
    result = dict(source='Earlier known users, both choices of the same two exact ads, same screen order in both buyers',
                  source_train=EARLY, strata_mass=[.5,.5], cutoff_unix=1789689600,
                  source_test='Later users never seen in any pre-cutoff raw training slate, official users excluded',
                  objective='softplus(-sum of two chosen minus displayed alternative margins, including fixed nuisance offset)',
                  offset='6 screen-position terms and published user-item cosine, fit only on both early strata with equal total mass and ridge .025',
                  history='128 newest first; previously staged history only. Cosine with candidate, same-category and exact-ID flags, prior event type and source. No candidate ID, screen position or history item ID embeddings',
                  network='width16 event embedding/MLP, two width3 convolution blocks with dilations 1 and 4, masked max and mean over latest 4/16/64/128 events; bag uses pointwise blocks and one global pool',
                  init_seed=SEED, epochs=4, quarter_batch_size=BATCH, train_shuffles=TRAIN_SHUFFLES,
                  optimizer='AdamW peak 0.001, 75-step warmup, cosine to 0.0002, weight decay .02, gradient norm clipped to 1.5',
                  sham_eval_salt=MAIN_SHUFFLE, intervention_salts=INTERVENTIONS,
                  shuffle='SplitMix64 key from feed ID, slot, and salt; same bijective whole-event permutation for every candidate in feed; right padding stays in place.',
                  export='feed_id,item_id,real,sham,bag,real_order_sham4,sham_order_sham4,sham_real_order, all logits exclude nuisance and user-item cosine.',
                  stopping='exact 4 epochs, independent of any late or official labels', model_source_sha256=filehash(Path(__file__)))
    record(HERE/'training_protocol.json', result)


def permutations(feed_keys, lengths, salt):
    slot = np.arange(128, dtype='uint64')[None, :]
    output = np.empty((len(lengths),128), 'u1')
    for first in range(0,len(lengths),4096):
        sl=slice(first, first+4096)
        feed=feed_keys[sl,None].astype('uint64')
        z=((feed << np.uint64(32)) ^ (slot*np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64(salt))
        z=(z^(z>>np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z=(z^(z>>np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z=z^(z>>np.uint64(31))
        mask=slot<lengths[sl,None]
        order=np.argsort(np.where(mask,z,np.iinfo('u8').max),axis=1,kind='stable')
        output[sl]=np.where(mask,order,slot)
    return output


def gpu(a):
    return torch.from_numpy(np.array(a,copy=True,order='C')).cuda()


class Inputs:
    def __init__(self, arrays):
        self.feed_key=arrays['feed_key']
        self.length=arrays['hlen']
        self.cos=gpu(arrays['cos'])
        self.match=gpu(arrays['match'])
        self.ctx=gpu(arrays['ctx'])
        self.hlen=gpu(self.length)
        self.types=gpu(arrays['history_type'])
        self.sources=gpu(arrays['history_source'])
        self.slot=torch.arange(128,device='cuda')[None,:]
        self.perms={}

    def permute(self,salt):
        if salt is not None and salt not in self.perms:
            self.perms[salt]=gpu(permutations(self.feed_key,self.length,salt))

    def batch(self, rows, salt):
        g=self.ctx[rows].long()
        c=self.cos[rows]; m=self.match[rows]
        t=self.types[g]; s=self.sources[g]
        if salt is not None:
            p=self.perms[salt][g].long()
            c=c.gather(1,p);m=m.gather(1,p);t=t.gather(1,p);s=s.gather(1,p)
        # uint8 hlen contains 128, so avoid signed-int8 arithmetic for the mask.
        return c,m,t,s,self.slot<self.hlen[g,None]


def join_source(sets):
    sizes=[len(z['cos'])//4 for z in sets]
    groups=np.cumsum([0]+[len(z['hlen']) for z in sets])
    arrays={k:np.concatenate([z[k] for z in sets]) for k in FIELDS if k!='ctx'}
    arrays['ctx']=np.concatenate([z['ctx']+int(groups[i]) for i,z in enumerate(sets)])
    mass=np.concatenate([np.full(n,.5/n) for n in sizes])
    nu=np.concatenate([nuisance_design(z) for z in sets])
    beta=nuisance(nu,mass)
    return Inputs(arrays),gpu((nu@beta).astype('f4')),gpu((len(mass)*mass).astype('f4')),beta,sizes


def nuisance_design(z):
    p=np.asarray(z['pos'],dtype='f8')
    f=np.stack([np.log1p(p),1./np.log2(p+2),p/z['size'],p<3,p<10,p<30,z['user_cos']],axis=-1)
    f=f.reshape(-1,4,7)
    return f[:,0]-f[:,1]+f[:,2]-f[:,3]


class Trajectory(nn.Module):
    def __init__(self,bag=False):
        super().__init__()
        self.bag=bag
        self.event_type=nn.Embedding(32,4)
        self.event_source=nn.Embedding(64,4)
        self.event=nn.Linear(16,16)
        self.blocks=nn.ModuleList([nn.Conv1d(16,16,kernel_size=1 if bag else 3,
                        padding=0 if bag else dilation,dilation=1 if bag else dilation) for dilation in (1,4)])
        self.head=nn.Sequential(nn.Linear(32 if bag else 128,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.normal_(self.head[-1].weight,std=.005)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,c,m,t,s,live):
        valid=c!=-128
        v=c.float().masked_fill(~valid,0)/127
        same=(m&1)!=0
        exact=(m&2)!=0
        f=torch.stack((v,v.square(),(v-.35).relu(),(v-.65).relu(),valid,same,exact,v*same),dim=2)
        features=torch.cat((f,self.event_type(t.long().clamp(0,31)),self.event_source(s.long().clamp(0,63))),dim=2)
        x=F.silu(self.event(features)).transpose(1,2)
        mask=live[:,None,:]
        x=x*mask
        for conv in self.blocks:
            x=(x+F.silu(conv(x)))*mask
        pools=[]
        for window in ((128,) if self.bag else (4,16,64,128)):
            w=mask[:,:,:window]; xx=x[:,:,:window].float()
            avg=xx.sum(2)/w.sum(2).clamp_min(1)
            mx=xx.masked_fill(~w,-1e4).amax(2)
            pools.extend((avg,torch.where(w.any(2),mx,0)))
        with torch.autocast('cuda',enabled=False):
            y=self.head(torch.cat(pools,dim=1)).squeeze(1)
        return y*live[:,0]


def save_model(path,bundle):
    tmp=path.with_suffix('.partial')
    torch.save(bundle,tmp)
    os.replace(tmp,path)


def train():
    protocol()
    sets=[load(name) for name in EARLY]
    data,offset,weights,beta,sizes=join_source(sets)
    N=sum(sizes)
    assert len(data.cos)==4*N
    training={'gpu':torch.cuda.get_device_name(),'sizes':sizes,'offset':beta.tolist(),'arms':{},
              'source_sha256':{name:filehash(WORK/name/'dataset.json') for name in EARLY}}
    quad=torch.arange(4,device='cuda')[None,:]
    for arm in ARMS:
        torch.manual_seed(SEED)
        model=Trajectory(arm=='bag').cuda().train()
        optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02,fused=True)
        nsteps=math.ceil(N/BATCH)
        records=[]
        start=time.monotonic()
        for epoch in range(4):
            salt=TRAIN_SHUFFLES[epoch] if arm=='sham' else None
            data.permute(salt)
            rng=np.random.default_rng(4782+epoch)
            seq=gpu(rng.permutation(N).astype('i4'))
            risks=torch.zeros(2,device='cuda')
            for step,ids in enumerate(seq.split(BATCH)):
                glob=step+nsteps*epoch
                frac=max(0.,glob-75)/(4*nsteps-75)
                lr=.001*min((glob+1)/75,1)*(.2+.8*.5*(1+math.cos(math.pi*frac)))
                optim.param_groups[0]['lr']=lr
                rows=(ids.long()[:,None]*4+quad).flatten()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    scores=model(*data.batch(rows,salt)).view(-1,4)
                delta=scores[:,0]-scores[:,1]+scores[:,2]-scores[:,3]
                wt=weights[ids]
                loss=(wt*F.softplus(-offset[ids]-delta)).mean()
                optim.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.5)
                optim.step()
                risks+=torch.stack((loss.detach()*len(ids),(wt*(offset[ids]+delta>0)).sum().detach()))
                if step==0 and epoch==0:print('first step',arm,flush=True)
            risk,acc=(risks/N).tolist()
            records.append(dict(epoch=epoch+1,loss=risk,accuracy=acc,elapsed=time.monotonic()-start))
            print(arm,records[-1],flush=True)
            if salt is not None:del data.perms[salt]
        path=WORK/f'trajectory-{arm}.pt'
        save_model(path,dict(model=model.state_dict(),offset=beta.tolist(),arm=arm,seed=SEED))
        training['arms'][arm]=dict(train=records,sha256=filehash(path),parameters=sum(p.numel() for p in model.parameters()))
        record(HERE/'fit.json',training)


def pred(models,z):
    data=Inputs(z)
    for salt in [MAIN_SHUFFLE,*INTERVENTIONS]:data.permute(salt)
    n=len(data.cos)
    values={k:np.empty(n,'f4') for k in OUTPUTS}
    checked=False
    with torch.inference_mode():
        for first in range(0,n,ROWS_PER_PREDICTION):
            last=min(first+ROWS_PER_PREDICTION,n); sl=slice(first,last)
            def answer(model,batch):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    return model(*batch)
            original=data.batch(sl,None)
            tmp={arm:answer(models[arm],original) for arm in ('real','bag')}
            tmp['sham_real_order']=answer(models['sham'],original)
            single=data.batch(sl,MAIN_SHUFFLE)
            tmp['sham']=answer(models['sham'],single)
            if not checked:
                # BF16 pooling is run in FP32, but CUDA convolution may change its reduction path.
                shuffled=answer(models['bag'],single)
                error=float((tmp['bag']-shuffled).abs().max().item())
                if error>5e-5:raise AssertionError(f'bag permutation discrepancy {error}')
                checked=True
            for arm in ('real','sham'):tmp[arm+'_order_sham4']=torch.zeros_like(tmp['real'])
            for salt in INTERVENTIONS:
                batch=data.batch(sl,salt)
                for arm in ('real','sham'):tmp[arm+'_order_sham4']+=answer(models[arm],batch)*.25
            for k,v in tmp.items():values[k][sl]=v.float().cpu().numpy()
    assert all(np.isfinite(v).all() for v in values.values())
    return values


def performance(scores):
    tie=np.abs(scores)<=1.e-10
    return dict(count=len(scores),correct=int(((scores>0)&~tie).sum()),ties=int(tie.sum()),
                accuracy=float((((scores>0)&~tie)+tie*.5).mean()),logloss=float(np.logaddexp(0,-scores).mean()))


def results(z,values,beta):
    nu=nuisance_design(z)
    scores={'cosine':nu[:,-1]*beta[-1],'nuisance':nu@beta}
    for arm,raw in values.items():
        m=raw.astype('f8').reshape(-1,4)
        d=m[:,0]-m[:,1]+m[:,2]-m[:,3]
        scores[arm]=d
        scores['cosine+'+arm]=scores['cosine']+d
        scores['nuisance+'+arm]=scores['nuisance']+d
    pairs={}
    w=scores['nuisance+real']
    for ref in ('nuisance','nuisance+sham','nuisance+bag','nuisance+real_order_sham4'):
        v=scores[ref]
        pairs[ref]=dict(corrected=int(((w>0)&(v<0)).sum()),broke=int(((w<0)&(v>0)).sum()),
                delta_accuracy=performance(w)['accuracy']-performance(v)['accuracy'])
    return dict(scores={k:performance(v) for k,v in scores.items()},paired_comparison=pairs)


def evaluate(tags):
    models={};beta=None
    for arm in ARMS:
        ck=torch.load(WORK/f'trajectory-{arm}.pt',weights_only=True,map_location='cpu')
        model=Trajectory(arm=='bag');model.load_state_dict(ck['model'])
        models[arm]=model.cuda().eval()
        beta=np.array(ck['offset'])
    for name in tags:
        z=load(name)
        start=time.monotonic()
        vals=pred(models,z)
        if name in ('val','test'):
            path=WORK/f'values-{name}.parquet';tmp=path.with_suffix('.partial')
            k=(z['feed'].astype('uint64')<<np.uint64(32))|z['item'].astype('uint64')
            assert np.all(k[1:]>k[:-1])
            pl.DataFrame(dict(feed_id=z['feed'],item_id=z['item'],**vals)).write_parquet(tmp)
            os.replace(tmp,path)
            info=dict(file=str(path),rows=len(k),feeds=len(z['feed_key']),finite=True,sorted_unique=True,
                      sha256=filehash(path),dataset_sha256=filehash(WORK/name/'dataset.json'),elapsed=time.monotonic()-start)
            record(HERE/f'export-{name}.json',info);print(name,info,flush=True)
        else:
            report=results(z,vals,beta)
            report['dataset_sha256']=filehash(WORK/name/'dataset.json')
            record(HERE/f'source-{name}.json',report)
            print(name,{k:round(report['scores'][k]['accuracy'],5) for k in ('nuisance','nuisance+real','nuisance+sham','nuisance+bag')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','predict','protocol'])
    parser.add_argument('sets',nargs='*')
    args=parser.parse_args()
    if args.action=='protocol':protocol()
    else:
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA device required')
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=True
        if args.action=='train':train()
        if args.sets or args.action=='predict':evaluate(args.sets or LATE)
