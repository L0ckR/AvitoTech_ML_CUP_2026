"""Ten-epoch F6 training with bounded memory, complete optimizer state and immutable milestones."""
import argparse
from contextlib import nullcontext
import json
import math
from time import monotonic

import numpy as np
import torch

from .normalization import BASIS, HERE, JOB, f6_model
from .. import data, learn
from ..full_epochs import lock
from ..packed61 import worker as packed
from ..prefetch import Window
from ..gru501.model import optimizers
from ..gru501.production import worker as training
from ... import evaluate as ev
from ...performance_audit.packing import group


STAGES=(128,512,1024,2560,5120)
SEED=93
WIDTH=8


def read(p):
    return json.loads(p.read_text())


def plan():
    ref,order,steps,feeds,rows,excluded=packed.specification()
    source=read(HERE/'source.json'); args=source['args'];norm=read(HERE/'normalization.json')
    if not (source['blob']=='de2fe03cb366c077b82cca3866454ef88c34eecf' and args['seed']==93 and
            args['xt']=='cvnd' and args['retr_m']==16 and args['attn_gate'] and args['muon'] and args['lr']==.001 and
            len(order)==5120 and ev.sha(BASIS)==norm['sha'] and len(norm['batches'])==40):
        raise ValueError('F6 source contract changed')
    recipe=dict(seed=SEED,author_blob=source['blob'],native_source=ref['native_source'],steps=int(sum(steps)),
                protocol_sha=ev.sha(HERE/'protocol.md'),population_sha=norm['sha'],source_order=ref['plan_sha'],
                donor_sha=ref['donor_archive_sha'],excluded_sha=ref['excluded_sha'],worker_sha=ev.sha(HERE/'worker.py'))
    return recipe,order,steps,feeds,rows,excluded


def rates(step,total):
    if not 0<=step<total:raise ValueError('Step outside registered schedule')
    cool=round(.8*total)
    if step<500:return .001*(step+1)/500,.5,False
    if step<cool:return .001,.5,False
    r=1-math.sqrt((step-cool)/max(1,total-cool))
    return .001*(.03+.97*r),.1+.4*r,True


def update(model,opts,ds,ids,step,total,cfg):
    lr,aux,_=rates(step,total)
    for opt in opts:
        for pg in opt.param_groups:pg['lr']=lr
        opt.zero_grad(set_to_none=True)
    logical_mass=ds.dom[torch.as_tensor(ids,device=ds.device),0].sum().clamp_min(1e-6)
    lib=data.sources()[0]
    micro=data.microbatches(ds,ids,cfg.micro_slots,cfg.micro_feeds)
    losses=torch.zeros(2,device=ds.device)
    for sub in micro:
        b=ds.gather(sub,with_pos=True);dense=model.dense(b)
        with training.amp(cfg.device):score=model(b,dense,use_pos=True)
        primary,position=training.losses(score,model.aux_out,b,logical_mass,lib)
        (primary+aux*position).backward()
        losses+=torch.stack((primary.detach()*512,position.detach()))
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    for opt in opts:opt.step()
    return losses.tolist()


def members(device):
    torch.manual_seed(SEED)
    model=f6_model().to(device)
    if sum(p.numel() for p in model.parameters())!=1006199:
        raise ValueError('Wrong F6 architecture')
    moments=packed.load(BASIS)
    model.set_norm(moments['mean'].to(device),moments['std'].to(device))
    return model,optimizers(model,.001)


def milestone(state):
    end=state['index']
    if end in (*STAGES,8):
        path=JOB/f'{end}.pt'
        if path.exists():
            prev=packed.load(path)
            if (prev['recipe']!=state['recipe'] or prev['step']!=state['step'] or
                    not packed.same_weights(prev['model'],state['model'])):raise ValueError('Conflicting milestone')
        else:
            learn.atomic_pt(path,{k:state[k] for k in ('model','recipe','step','index')})
    ev.write_report(JOB/'progress.json',dict(index=end,step=state['step'],last=state['records'][-1],protocol_sha=state['recipe']['protocol_sha']))


def steps_for_group(ds,eligible,index,step,total):
    rng=np.random.default_rng(SEED*137+index)
    ordered=ds.batches(eligible,shuffle=True,rng=rng)
    if not np.array_equal(np.sort(np.concatenate(ordered)),eligible):raise ValueError('Missing ordinary visit')
    if step+len(ordered)<=round(.8*total):return ordered,0
    pool=eligible[ds.dom[torch.as_tensor(eligible,device=ds.device),1].detach().cpu().numpy()>.5]
    if not len(pool):raise ValueError('No available exploration menus in cooldown group')
    rand=np.random.default_rng(SEED+index+1); draws=iter(())
    mixed=[]; replaced=0
    for j,ids in enumerate(ordered):
        if rates(step+j,total)[2] and rand.random()<.1:
            alt=next(draws,None)
            if alt is None:
                draws=iter(ds.batches(pool,shuffle=True,rng=rand));alt=next(draws)
            ids=alt; replaced+=1
        mixed.append(ids)
    return mixed,replaced


def run(stop,device):
    if stop%WIDTH or stop<8 or stop>5120:raise ValueError('Expected full groups of eight')
    JOB.mkdir(exist_ok=True);cfg=training.setup(device)
    with lock(JOB/'training.lock'):
        recipe,order,steps,feeds,rows,excluded=plan();total=recipe['steps']; resume=JOB/'resume.pt'
        model,opts=members(device); index=step=0;records=[]
        if resume.exists():
            state=packed.load(resume);index=state['index'];step=state['step'];records=state['records']
            if (state['recipe']!=recipe or index!=8*len(records) or step!=sum(steps[:index//8]) or
                    any(r['parts']!=order[8*j:8*j+8] for j,r in enumerate(records))):raise ValueError('Invalid F6 resume')
            training.load_into(state,model,opts);milestone(state);del state
        if index>=stop:return
        bank=learn.train.vectors('train');model.train()
        with (Window(JOB,order,index,stop,4) if device=='cuda' else nullcontext(((p,None) for p in order[index:stop]))) as source:
            entries=iter(source)
            for first in range(index,stop,8):
                sets=[];masks=[];ids=[];began=monotonic()
                for expected in order[first:first+8]:
                    part,cache=next(entries)
                    if part!=expected:raise ValueError('Wrong source shard')
                    sh,ds=data.prepare('train',part,bank,device,context_root=cache);training.fix_domain(ds)
                    mask=~np.isin(sh.uid,excluded);masks.append(mask);ids.append(sh.feed[mask]);sets.append(ds)
                ds=group.concatenate(sets); del sets,sh
                eligible=np.flatnonzero(np.concatenate(masks)); source_rows=int(ds.M_np[eligible].sum())
                batches,nmixed=steps_for_group(ds,eligible,first,step,total); j=first//8
                if (len(batches),len(eligible),source_rows)!=(steps[j],feeds[j],rows[j]):raise ValueError('Group coverage mismatch')
                summed=np.zeros(2); visits=0; candidate_visits=0
                for offset,batch in enumerate(batches):
                    torch.manual_seed(SEED*777+step)
                    summed+=update(model,opts,ds,batch,step,total,cfg);step+=1;visits+=len(batch);candidate_visits+=int(ds.M_np[batch].sum())
                    if offset==0 or (offset+1)%8==0:
                        ev.write_report(JOB/'working.json',dict(device=device,group_start=first,progress=offset+1,group_steps=len(batches),
                                        step=step,actual_feed_visits=visits,actual_candidate_visits=candidate_visits,seconds=monotonic()-began))
                r=dict(parts=order[first:first+8],updates=len(batches),eligible=len(eligible),candidate_rows=source_rows,
                       feed_sha=learn.digest(np.concatenate(ids)),actual_visits=visits,actual_rows=candidate_visits,
                       step=step,cooldown_replacements=nmixed,lr=rates(step-1,total)[0],aux_weight=rates(step-1,total)[1],
                       click_loss=summed[0]/visits,aux_loss=summed[1]/len(batches),device=device)
                records.append(r);state=training.new_state(model,opts,recipe,first+8,step,records)
                learn.atomic_pt(resume,state);milestone(state);del state,ds
                print('Committed F6',first+8,step,visits,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--stop',type=int,required=True);cli.add_argument('--device',choices=['cpu','cuda'],required=True)
    a=cli.parse_args();run(a.stop,a.device)
