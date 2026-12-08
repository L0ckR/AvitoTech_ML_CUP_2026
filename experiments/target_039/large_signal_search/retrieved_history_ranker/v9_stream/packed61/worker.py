"""Seed-61 streaming v9, with one logical sampler and a single AdamW state per eight native shards."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from .. import data,learn
from ..full_epochs import lock,same_weights
from ..prefetch import Window
from ... import evaluate as ev
from ...collab_input import pair
from ...performance_audit.packing import group,schedule
from ...train_collab import export as donor

HERE=Path(__file__).resolve().parent
NAME='v9-adam61-packed8-gpu'
JOB=learn.ROOT/NAME
SEED=61
WIDTH=8
TUNING=SimpleNamespace(device='cuda',micro_slots=14000,micro_feeds=128)
CHECKPOINTS={128,512,1024,2560,5120}


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def plan():
    first=schedule.plan_parts()
    order=first+sum([np.random.default_rng(SEED+i).permutation(first).tolist() for i in range(1,10)],[])
    if len(order)!=5120 or any(sorted(order[i:i+512])!=list(range(512)) for i in range(0,5120,512)):
        raise ValueError('Non-permutation in the epoch schedule')
    return order


def specification():
    """Compute the true cosine horizon from the packed length buckets in every independently permuted epoch."""
    excluded=pair.excluded_buyers()
    order=plan()
    counts=[];rows=[];history=sha256()
    for p in range(512):
        source=schedule.DATA/'train'/f'{p:03d}'
        sizes=np.load(source/'size.npy',mmap_mode='r')
        user=np.load(source/'uid.npy',mmap_mode='r')
        feeds=np.load(source/'feed.npy',mmap_mode='r')
        eligible=~np.isin(user,excluded)
        sizes=sizes[eligible]
        history.update(feeds[eligible].astype('<i4',copy=False).tobytes())
        history.update(sizes.astype('<i4',copy=False).tobytes())
        counts.append(np.bincount((sizes+15)//16,minlength=20)[1:])
        rows.append(sizes.sum())
    counts=np.asarray(counts); rows=np.array(rows)
    capacity=np.minimum(512,32768//(16*np.arange(1,20)))
    blocks=np.asarray(order).reshape(-1,WIDTH)
    bucket=counts[blocks].sum(1)
    steps=((bucket+capacity-1)//capacity).sum(axis=1)
    eligible=bucket.sum(axis=1)
    candidates=rows[blocks].sum(axis=1)
    if not np.all(eligible.reshape(10,-1).sum(1)==3_144_052) or not np.all(candidates.reshape(10,-1).sum(1)==246_153_794):
        raise ValueError('Official source coverage differs from the verified training split')
    recipe=dict(architecture='v9_e10',seed=SEED,epochs=10,pack_width=WIDTH,max_feeds=512,candidate_budget=32768,
                micro_feeds=128,micro_slots=14000,normalization_first_shard_visits=512,optimizer='AdamW',
                lr=.001,betas=[.9,.98],warmup=500,plan_sha=learn.digest(np.asarray(order,'<i4')),
                total_steps=int(steps.sum()),epoch_steps=steps.reshape(10,-1).sum(1).tolist(),native_source=learn.SHA,
                native_donor_fields=list(donor.FIELDS),donor_archive_sha=ev.sha(donor.HERE/'full.json'),
                source_eligible_sha=history.hexdigest(),excluded_sha=learn.digest(excluded),
                protocol_sha=ev.sha(HERE/'protocol.md'))
    return recipe,order,steps,eligible,candidates,excluded


def make_model(device):
    torch.manual_seed(SEED)
    model=data.source_model().to(device)
    learn.cpu_heads(model,device)
    groups=[dict(params=[p for n,p in model.named_parameters() if (p.ndim>=2 and 'emb' not in n)==decay],
                 weight_decay=.02 if decay else 0.) for decay in (True,False)]
    return model,torch.optim.AdamW(groups,lr=.001,betas=(.9,.98))


def restore(state,recipe,plan,steps,feeds,rows,model,opt):
    records=state['records'];end=state['index']
    if state['recipe']!=recipe or end!=len(records)*WIDTH or not 0<end<=len(plan):
        raise ValueError('Different trajectory, schedule or packed-group boundary')
    combined=0
    for j,r in enumerate(records):
        combined+=int(steps[j])
        if ((r['index'],r['parts'],r['steps'],r['updates'],r['feeds'],r['candidates']) !=
                ((j+1)*WIDTH,plan[j*WIDTH:(j+1)*WIDTH],combined,int(steps[j]),int(feeds[j]),int(rows[j]))):
            raise ValueError('Wrong counts, source order or accumulated step')
    if combined!=state['step']:
        raise ValueError('Optimizer horizon mismatch')
    from ..full_epochs import check_optimizer
    check_optimizer(state)
    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
    return end,combined,records


def batch_order(ds,eligible,start):
    order=ds.batches(eligible,shuffle=True,rng=np.random.default_rng(137*SEED+start))
    if not np.array_equal(np.sort(np.concatenate(order)),eligible):
        raise ValueError('A source feed was skipped or consumed twice')
    return order


def learn_group(ds,eligible,start,model,opt,at,total,args,lib):
    batches=batch_order(ds,eligible,start)
    torch.manual_seed(777*SEED+start)
    model.train()
    loss=0.;micro=0
    keys=sha256()
    for delta,ids in enumerate(batches):
        n,l=learn.update(model,opt,ds,ids,at+delta,total,args,lib)
        keys.update(np.array([len(ids)],'<i4').tobytes())
        keys.update(ids.astype('<i4',copy=False).tobytes())
        micro+=n;loss+=l
    if not np.isfinite(loss):
        raise ValueError('Nonfinite listwise objective')
    return dict(updates=len(batches),physical_batches=micro,mean_click_loss=loss/len(eligible),
                ordered_local_feed_indices_sha=keys.hexdigest())


def publish(folder,state):
    """Persist the authoritative model+AdamW before any receipts derived from it."""
    learn.atomic_pt(folder/'resume.pt',state)
    boundary_derived(folder,state)


def boundary_derived(folder,state):
    end=state['index']
    if end in CHECKPOINTS or end%512==0:
        target=folder/f'{end}.pt'
        if target.exists():
            old=load(target)
            if old['recipe']!=state['recipe'] or old['records']!=state['records'] or not same_weights(old['model'],state['model']):
                raise ValueError('Conflicting model at an already-committed boundary')
        else:
            learn.atomic_pt(target,{k:v for k,v in state.items() if k!='optimizer'})
    ev.write_report(folder/'progress.json',dict(index=end,step=state['step'],total_steps=state['recipe']['total_steps'],
                    last=state['records'][-1],protocol_sha=state['recipe']['protocol_sha']))


def train_to(stop):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    if stop%WIDTH or not 0<stop<=5120:raise ValueError('Expected a whole number of eight-shard groups')
    JOB.mkdir(parents=True,exist_ok=True)
    learn.configure_cuda('cuda',10)
    with lock(JOB/'training.lock'):
        recipe,order,steps,feeds,rows,excluded=specification()
        model,opt=make_model('cuda')
        start=at=0; records=[];resume=JOB/'resume.pt'
        if resume.exists():
            state=load(resume)
            start,at,records=restore(state,recipe,order,steps,feeds,rows,model,opt)
            boundary_derived(JOB,state)
            del state
        if start>=stop:return
        lib,*_=learn.sources()
        bank=learn.train.vectors('train')
        with Window(JOB,order,start,stop,4) as window:
            source=iter(window)
            for index in range(start,stop,WIDTH):
                started=monotonic();parts=[];masks=[];feed_keys=[];inputs=[];norm_rows=0
                for part in order[index:index+WIDTH]:
                    actual,cache=next(source)
                    if actual!=part:raise ValueError('Wrong source shard in prefetch')
                    sh,ds=data.prepare('train',part,bank,'cuda',context_root=cache)
                    ok=~np.isin(sh.uid,excluded)
                    if index==0 and not parts:
                        norm_rows=learn.statistics(model.eval(),ds,np.flatnonzero(ok),TUNING)
                    parts.append(ds);masks.append(ok);feed_keys.append(sh.feed[ok])
                    inputs.append(ev.sha(donor.path(part)))
                dataset=group.concatenate(parts)
                del ds,sh,parts
                eligible=np.flatnonzero(np.concatenate(masks))
                j=index//WIDTH
                if (len(eligible)!=feeds[j] or dataset.M_np[eligible].sum()!=rows[j]):raise ValueError('Packed group differs from plan')
                prepared=monotonic()
                scores=learn_group(dataset,eligible,index,model,opt,at,recipe['total_steps'],TUNING,lib)
                if scores['updates']!=steps[j]:raise ValueError('Actual optimizer step count differs from schedule')
                at+=scores['updates']
                record=dict(index=index+WIDTH,parts=order[index:index+WIDTH],steps=at,feeds=len(eligible),candidates=int(rows[j]),
                    eligible_native_feed_sha=learn.digest(np.concatenate(feed_keys)),native_donor_shas=inputs,normalization_rows=norm_rows,
                    prepare_seconds=prepared-started,train_seconds=monotonic()-prepared,**scores)
                records.append(record)
                publish(JOB,dict(recipe=recipe,index=index+WIDTH,step=at,records=records,model=model.state_dict(),optimizer=opt.state_dict()))
                print(record,flush=True)
                del dataset


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stop',type=int,required=True)
    train_to(cli.parse_args().stop)
