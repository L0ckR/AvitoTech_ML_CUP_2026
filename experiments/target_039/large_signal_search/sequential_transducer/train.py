"""Stream a single epoch of complete logged slates through all matched rankers."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .batches import GPUBlock, batches
from .data import ROOT, Shard, parts, vectors
from .model import Ranker, inputs, auxiliary_loss

HERE = Path(__file__).resolve().parent
ARMS = ('hstu', 'softmax', 'hstu_noaux')
MILESTONES = (16, 128, 512)
TOTAL = 3144052


def load_bank(split, device):
    raw = vectors(split)
    bank = torch.empty(raw.shape, dtype=torch.int8, device=device)
    for start in range(0, len(raw), 524288):
        block=raw[start:start+524288]
        bank[start:start+len(block)].copy_(torch.from_numpy(block.copy()))
    return bank


def ranking_loss(logits, batch):
    target = batch['target'].float().clamp_min(0)
    positive = target.sum(1)
    logp = logits.masked_fill(batch['pad'], -1e4).log_softmax(1)
    per_feed = -(target * logp).sum(1) / positive.clamp_min(1)
    return per_feed.sum() / (positive>0).sum().clamp_min(1)


def atomic_save(data, file):
    tmp = file.with_suffix('.writing')
    torch.save(data, tmp)
    os.replace(tmp,file)


def initialize(seed, device):
    models={}; opts={}
    for arm in ARMS:
        torch.manual_seed(seed)
        model=Ranker(arm).to(device)
        bias_params = list(model.position.parameters())+list(model.edge.parameters())
        ordinary = [p for name,p in model.named_parameters() if not name.startswith(('position.','edge.'))]
        opts[arm]=torch.optim.AdamW([{'params':ordinary,'weight_decay':.005},
                                     {'params':bias_params,'weight_decay':0}],lr=.00065,fused=device=='cuda')
        models[arm]=model
    return models,opts


def public_users():
    u=np.unique(np.concatenate([Shard('val',k).uid for k in parts('val')]))
    assert len(parts('val'))==64
    return u[u>0]


def cycle(seed):
    rng=np.random.default_rng(seed+60103); order=[];previous=0
    for stop in MILESTONES:
        order.extend(rng.permutation(np.arange(previous,stop)).tolist());previous=stop
    assert len(set(order))==512
    return order


def source(seed, cap, batch_size, device):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cache=ROOT/'weights';cache.mkdir(exist_ok=True)
    models,opts=initialize(seed,device)
    latest=cache/f'source-progress-{seed}.pt'
    index=0; feeds=0; seen_rows=0; history_events=0; steps=0; total_positive=0; log=[]
    if latest.exists():
        s=torch.load(latest,map_location=device,weights_only=False)
        assert s['batch_size']==batch_size and s['seed']==seed
        for arm in ARMS:
            models[arm].load_state_dict(s['models'][arm]);opts[arm].load_state_dict(s['opts'][arm])
        index,feeds,steps,seen_rows,history_events,total_positive=[s[k] for k in ('index','feeds','steps','seen_rows','history_events','total_positive')];log=s['log']
    if index>=cap:
        print('trained',index,flush=True);return
    bank=load_bank('train',device)
    known=public_users(); plan=cycle(seed)
    print('training',seed,index,cap,'batch',batch_size,'parameters',sum(p.numel() for p in models['hstu'].parameters()),flush=True)
    for j in range(index,cap):
        clock=time.monotonic(); part=plan[j]; shard=Shard('train',part)
        permitted=np.flatnonzero(~np.isin(shard.uid,known));rng=np.random.default_rng(654813+part+seed)
        block=GPUBlock(shard,device); running=torch.zeros((len(ARMS),2),device=device); ordered=[]
        for ids in batches(shard,permitted,batch_size,rng,True):
            batch=block.batch(ids)
            with torch.autocast(device,dtype=torch.bfloat16):
                d=inputs(batch,bank)
            d['uid']=torch.as_tensor(np.array(shard.uid[ids]),device=device)
            lr=min(1,(feeds+len(ids))/16384)*(.14+.86*(1+math.cos(math.pi*feeds/TOTAL))*.5)
            # Reset the dropout generator once per arm, with equal initial weights and batch order.
            for arm_id,(arm,model) in enumerate(models.items()):
                opt=opts[arm]; opt.zero_grad(set_to_none=True)
                opt.param_groups[0]['lr']=.00065*lr
                opt.param_groups[1]['lr']=.009*lr
                torch.cuda.manual_seed(seed+steps*3)
                with torch.autocast(device,dtype=torch.bfloat16):
                    logits,pairs=model(d,auxiliary=arm!='hstu_noaux')
                    primary=ranking_loss(logits+model.production_bias(batch),batch)
                    aux=auxiliary_loss(pairs,d)
                    loss=primary+.15*aux
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
                running[arm_id,0]+=primary.detach()*len(ids);running[arm_id,1]+=aux.detach()*len(ids)
            ordered.append(ids);feeds+=len(ids);steps+=1
        total_positive+=int(np.add.reduceat(shard.target.astype('i4'),shard.offset[:-1])[permitted].sum())
        seen_rows+=int(shard.size[permitted].sum());history_events+=int(shard.hlen[permitted].sum())
        stats=(running/len(permitted)).cpu().numpy().tolist();assert np.isfinite(stats).all()
        ordered=np.concatenate(ordered);assert np.array_equal(np.sort(ordered),permitted)
        card=dict(index=j+1,part=part,feeds=len(permitted),rows=int(shard.size[permitted].sum()),
                  total_feeds=feeds,total_steps=steps,loss=stats,seconds=time.monotonic()-clock,
                  order_hash=hashlib.sha256(shard.feed[ordered].tobytes()).hexdigest())
        log.append(card)
        if j<2 or (j+1)%8==0:print('shards',j+1,'feeds',feeds,'steps',steps,'loss',stats,'sec',round(card['seconds'],2),flush=True)
        if (j+1)%8==0 or j+1==cap:
            state=dict(seed=seed,batch_size=batch_size,index=j+1,feeds=feeds,steps=steps,seen_rows=seen_rows,history_events=history_events,total_positive=total_positive,
                       log=log,models={k:m.state_dict() for k,m in models.items()},opts={k:o.state_dict() for k,o in opts.items()})
            atomic_save(state,latest)
        if j+1 in MILESTONES:
            out=cache/str(j+1);out.mkdir(exist_ok=True)
            for arm,m in models.items():atomic_save(m.state_dict(),out/f'{arm}-{seed}-source.pt')
            report=dict(seed=seed,arms=ARMS,parameters=sum(p.numel() for p in models['hstu'].parameters()),
                        shards=j+1,feeds=feeds,source_positives=total_positive,rows=seen_rows,history_events=history_events,
                        steps=steps,max_gpu_gib=torch.cuda.max_memory_allocated()/2**30,shard_reports=log)
            (HERE/f'source-{j+1}-{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
    if cap==512:assert feeds==TOTAL and seen_rows==246153794 and history_events==348880705


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--cap',type=int,default=512);p.add_argument('--batch-size',type=int,default=128)
    a=p.parse_args();source(a.seed,a.cap,a.batch_size,'cuda')
