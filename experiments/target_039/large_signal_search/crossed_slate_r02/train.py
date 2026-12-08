"""A full r02 update from opposing choices of the exact same two offers."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from experiments.target_039.position_permutation.refit import train as canonical

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-crossed-slate-r02')
WEIGHTS=canonical.TEACHER/'seed-42/pretrained.pt'
WEIGHT_HASH='3c5cb441049a348033f64ec60b3b4ef0218c25c17290410a43d0e96640a03473'
ARMS=('real','ordinary','shuffled')
LATE=('late-same','late-diff','late-same-near','late-diff-near')
SEED=42
STEP=32
MICRO=8
LR=3.e-5
PENALTY=1.
KEYS=['feed_id','item_id']


def hashfile(p):
    with p.open('rb') as io:return hashlib.file_digest(io,'sha256').hexdigest()


def bytesum(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()


def record(p,d):
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)


def parquet(p,frame):
    tmp=p.with_suffix('.partial');frame.write_parquet(tmp);os.replace(tmp,p)


def state():
    assert hashfile(WEIGHTS)==WEIGHT_HASH
    p=torch.load(WEIGHTS,weights_only=True,map_location='cpu')
    assert p['model_params']['history_limit']==256 and p['model_params']['width']==128 and len(p['feature_names'])==33
    return p


def cuda(b):
    return {k:v.cuda() for k,v in b.items() if k not in ('position','pos','target')}


def load_models(p,arms):
    models={}
    for arm in arms:
        m=canonical.model_from(p,'cuda')
        if arm!='base':m.load_state_dict(torch.load(WORK/(arm+'.pt'),weights_only=True,map_location='cpu'),strict=True)
        models[arm]=m.eval()
    return models


@torch.inference_mode()
def val(only_base):
    p=state()
    d,_=canonical.prepare_validation(p);d.set_normalization(p['normalization'])
    keys=d.keys.select(KEYS).with_row_index('row').sort(KEYS)
    assert len(keys)==1389971 and len(d)==14423 and not keys.select(KEYS).is_duplicated().any()
    ids=keys['row'].to_numpy()
    cached=WORK/'base-val.parquet'
    arms=['base'] if only_base else list(ARMS)
    if not only_base and not cached.exists():arms=['base',*arms]
    models=load_models(p,arms);out={k:np.full(len(keys),np.nan,'f4') for k in arms}
    sizes=np.diff(d.offsets);length=np.diff(d.history_offsets)
    rows=np.lexsort((sizes,length//32,sizes//32))
    for first in range(0,len(rows),32):
        rr=rows[first:first+32];b=cuda(canonical.device_batch([d[int(k)] for k in rr],'cpu'))
        pos=np.concatenate([np.arange(d.offsets[g],d.offsets[g+1]) for g in rr])
        for k,m in models.items():out[k][pos]=m(b)[~b['candidate_padding']].float().cpu().numpy()
    assert all(np.isfinite(v).all() for v in out.values())
    df=keys.drop('row')
    if not only_base and 'base' not in arms:
        old=pl.read_parquet(cached);assert old.select(KEYS).equals(df);df=df.with_columns(old['base'])
    for k,v in out.items():df=df.with_columns(pl.Series(k,v[ids]))
    path=cached if only_base else WORK/'values-val.parquet'
    parquet(path,df)
    info=dict(path=str(path),sha256=hashfile(path),rows=len(df),feeds=len(d),keys_unique=True,
              incumbent_sha256=WEIGHT_HASH,prior_sha256=canonical.PRIOR_SUM,precision='native CUDA FP32, TF32 disabled',
              columns=df.columns,minmax={k:[float(df[k].min()),float(df[k].max())] for k in df.columns if k not in KEYS})
    record(HERE/('val-base.json' if only_base else 'val.json'),info);print('VAL',info,flush=True)


def plan(source):
    roster=source.rosters['early'];sizes=source.sizes['early']
    assert len(roster)==8192 and len(np.unique(roster[:,4:]))==16384
    assert np.array_equal(roster[:4096],source.rosters['early-same']) and np.array_equal(roster[4096:],source.rosters['early-diff'])
    rng=np.random.default_rng(26731);sides=[]
    for first in [0,4096]:
        rr=np.arange(first,first+4096)
        # Sort nearby lengths, then randomize within each block before combining categories.
        bucket=rng.permutation(rr);bucket=bucket[np.argsort(sizes[bucket].max(1),kind='stable')]
        for at in range(0,len(bucket),128):rng.shuffle(bucket[at:at+128])
        sides.append(bucket.reshape(-1,STEP//2))
    idx=np.column_stack(sides).reshape(-1,STEP)
    for row in idx:rng.shuffle(row)
    rng.shuffle(idx,axis=0)
    assert np.array_equal(np.sort(idx.ravel()),np.arange(8192))
    sign=np.ones(8192,dtype='f4')
    for first in [0,4096]:
        r=np.arange(first,first+4096);sign[rng.permutation(r)[:2048]]=-1
    return idx,sign


def chosen(logits,slots):
    assert logits.shape[0]==2*len(slots)
    values=logits.gather(1,slots.reshape(-1,2)).view(-1,2,2)
    return values.float()


def loss_step(values,arm,sign):
    margin=values[:,:,0]-values[:,:,1]
    if arm=='ordinary':return F.softplus(-margin).mean()
    joint=margin.sum(1)
    if arm=='shuffled':joint=joint*sign
    return .5*F.softplus(-joint).mean()


def anchor(logits,base,pad):
    n=(~pad).sum(1).clamp_min(1)
    delta=(logits.float()-base).masked_fill(pad,0.)
    centered=(delta-delta.sum(1,keepdim=True)/n[:,None]).masked_fill(pad,0.)
    return .5*(centered.square().sum(1)/n).mean()


def objective_check():
    a=torch.tensor([[[1.,-1.],[2.,-2.]],[[3.,-3.],[.5,-.5]]])
    off=torch.zeros_like(a,requires_grad=True);sg=torch.tensor([1.,-1.])
    grads={}
    for arm in ARMS:
        grad=torch.autograd.grad(loss_step(off,arm,sg),off)[0]
        grads[arm]=grad
    assert torch.equal(grads['real'],grads['ordinary']) and torch.equal(grads['shuffled'][0],grads['real'][0]) and torch.equal(grads['shuffled'][1],-grads['real'][1])
    assert loss_step(a,'real',sg)<loss_step(a,'ordinary',sg)
    pad=torch.tensor([[False,False,True],[False,False,False]])
    x=torch.tensor([[1.,2.,7.],[3.,2.,1.]])
    assert anchor(x+2,x,pad)==0 and anchor(x,x+7*pad,pad)==0
    return dict(equal_quartet_ordinary_gradient_at_tie=True,sham_sign_reverses_assignment_gradient=True,
                teacher_ignores_padding_and_per_feed_shift=True)


@torch.inference_mode()
def precompute(source,p,sequence):
    teacher=canonical.model_from(p,'cuda').eval()
    base=[];selected=np.empty((8192,4),'f4')
    for ids in sequence:
        batch=[]
        for ix in np.split(ids,STEP//MICRO):
            b,slots=source.batch('early',ix)
            b=cuda(b);slots=slots.long().cuda()
            s=teacher(b).float()
            assert not b['candidate_padding'].gather(1,slots.reshape(-1,2)).any()
            selected[ix]=chosen(s,slots).flatten(1).cpu().numpy()
            batch.append(s.cpu())
        base.append(batch)
    assert np.isfinite(selected).all()
    np.save(WORK/'baseline-early.npy',selected)
    return base


def train(arm,source,p,sequence,sign,ref):
    model=canonical.model_from(p,'cuda').train()
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01,fused=True)
    history=[];start=time.monotonic()
    for step,ids in enumerate(sequence):
        opt.zero_grad(set_to_none=True);total=torch.zeros(3,device='cuda')
        for micro,ix in enumerate(np.split(ids,STEP//MICRO)):
            torch.manual_seed(4200000+4*step+micro)
            inputs,slots=source.batch('early',ix);b=cuda(inputs);slots=slots.long().cuda()
            labels=torch.from_numpy(sign[ix]).cuda();target=ref[step][micro].cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):s=model(b)
            row=loss_step(chosen(s,slots),arm,labels);anc=anchor(s,target,b['candidate_padding'])
            loss=row+PENALTY*anc
            (loss*len(ix)/len(ids)).backward()
            total+=torch.stack([row.detach(),anc.detach(),loss.detach()])*len(ix)/len(ids)
        nnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append([*total.tolist(),float(nnorm)])
        if (step+1)%64==0:print(arm,step+1,np.mean(history[-64:],axis=0).round(5),round(time.monotonic()-start,1),flush=True)
    weights={k:v.detach().cpu() for k,v in model.state_dict().items()}
    changed=sum(not torch.equal(weights[k],p['state_dict'][k]) for k in weights)
    assert changed==len(weights)==46
    path=WORK/(arm+'.pt');tmp=path.with_suffix('.partial')
    torch.save(weights,tmp);os.replace(tmp,path)
    report=dict(arm=arm,steps=len(sequence),early_assignments=len(sequence.ravel()),training_seed=42,
        lr=LR,anchor_weight=PENALTY,changed_tensors=changed,elapsed=time.monotonic()-start,
        init_sha256=WEIGHT_HASH,weights_sha256=hashfile(path),plan_sha256=bytesum(sequence.astype('<i4')),
        step_columns=['choice_loss','centered_teacher_half_mse','total_loss','gradient_norm_before_clipping'],steps_log=history)
    record(HERE/(arm+'.json'),report)


def stats(x):
    return dict(n=len(x),mean_margin=float(np.mean(x)),accuracy=float(np.mean((x>0)+.5*(x==0))),
                loss=float(np.logaddexp(0.,-x).mean()),ties=int(np.sum(x==0)))


def summarize(values,pos):
    d=pos[:,:,0]-pos[:,:,1]
    out={}
    for arm,s in values.items():
        pp=s.reshape(-1,2,2);diff=pp[:,:,0]-pp[:,:,1];joint=diff.sum(1);rr={}
        for name,mask in [('all',np.ones(len(s),bool)),('same_screen_A_earlier_both',(d[:,0]<0)&(d[:,1]>0)),
              ('same_screen_B_earlier_both',(d[:,0]>0)&(d[:,1]<0)),('opposite_screen_both_chosen_earlier',(d<0).all(1)),
              ('opposite_screen_both_chosen_later',(d>0).all(1))]:
            if mask.any():rr[name]=stats(joint[mask])
        for name,mask in [('one_choice_earlier',d<0),('one_choice_later',d>0)]:
            if mask.any():rr[name]=stats(diff[mask])
        out[arm]=rr
    return out


@torch.inference_mode()
def predict_source(source,p):
    models=load_models(p,['base',*ARMS])
    for tag in (*LATE,'early'):
        if (WORK/f'source-{tag}.npz').exists() and (HERE/f'source-{tag}.json').exists():continue
        started=time.monotonic()
        roster=source.rosters[tag];n=len(roster)
        vals={k:np.full((n,4),np.nan,'f4') for k in models}
        order=np.argsort(source.sizes[tag].max(1),kind='stable')
        for first in range(0,n,8):
            ix=order[first:first+8];b,slots=source.batch(tag,ix);b=cuda(b);slots=slots.long().cuda()
            for k,model in models.items():vals[k][ix]=chosen(model(b),slots).flatten(1).cpu().numpy()
            if first%1024==0:
                print('source batches',tag,first,n,round(time.monotonic()-started,2),
                      int(torch.cuda.memory_reserved()/2**20),flush=True)
                if torch.cuda.memory_reserved()>2.5*2**30:torch.cuda.empty_cache()
        assert all(np.isfinite(x).all() for x in vals.values())
        if tag=='early':
            err=float(np.max(np.abs(vals['base']-np.load(WORK/'baseline-early.npy'))))
            assert err<.001
        pos=source.positions[tag].astype('i4')
        path=WORK/f'source-{tag}.npz';tmp=WORK/f'source-{tag}-partial.npz'
        np.savez(tmp,roster=roster,positions=pos,**vals);os.replace(tmp,path)
        scores=summarize(vals,pos)
        record(HERE/f'source-{tag}.json',dict(tag=tag,quartets=n,roster_sha256=bytesum(roster),
               source_archive_sha256=hashfile(path),source_is_new_for_finetune=tag!='early',
               caveat='The existing production checkpoint was previously trained on production labels from both source periods. Inspect changes against identical frozen logits.',scores=scores))
        print('SOURCE',tag,n,{k:round(v['all']['accuracy'],5) for k,v in scores.items()},flush=True)


def execute():
    from .data import Source
    p=state();source=Source(normalization=p['normalization'])
    plan1,flip=plan(source);np.savez(WORK/'schedule.npz',assignments=plan1,sham_orientation=flip)
    card=dict(seed=42,params=p['model_params'],fit=8192,steps=256,arms=ARMS,early_per_stratum=4096,largest_source_period_timestamp=1789689472,
              model_sha256=WEIGHT_HASH,plan_sha256=bytesum(plan1.astype('<i4')),schedule_sha256=hashfile(WORK/'schedule.npz'),
              roster_sha256=bytesum(source.rosters['early']),source_stats_caveat='late source may have been seen in original r02 pretraining',
              choice_loss='real and shuffled 0.5*softplus(-signed sum), ordinary mean of two softplus(-margin)',
              anchor='0.5*per-feed mean squared difference from frozen FP32 teacher after per-feed mean subtraction',
              optimizer='AdamW lr=3e-5, weight_decay=.01, norm clipping=1',local_gpu=torch.cuda.get_device_name(),checks=objective_check())
    record(HERE/'training.json',card)
    todo=[arm for arm in ARMS if not resume_ok(arm,card['plan_sha256'],card['roster_sha256'])]
    if todo:
        teachers=precompute(source,p,plan1)
        for arm in todo:
            train(arm,source,p,plan1,flip,teachers)
            rc=HERE/(arm+'.json');j=json.loads(rc.read_text());j['roster_sha256']=card['roster_sha256'];record(rc,j)
    predict_source(source,p)


def resume_ok(arm,plan_sha,roster_sha):
    path=WORK/(arm+'.pt');receipt=HERE/(arm+'.json')
    if not path.is_file() or not receipt.is_file():return False
    m=json.loads(receipt.read_text())
    return m.get('plan_sha256')==plan_sha and m.get('roster_sha256')==roster_sha and m.get('weights_sha256')==hashfile(path)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=['val-base','train','val','source','check'])
    cli.add_argument('--wait-for-stage',action='store_true')
    arg=cli.parse_args();WORK.mkdir(exist_ok=True)
    if arg.mode=='train' and arg.wait_for_stage:
        deadline=time.monotonic()+1200
        while not (WORK/'pilot/ready.json').is_file():
            if time.monotonic()>deadline:raise TimeoutError('Source stage not published in 20 minutes')
            time.sleep(2)
    canonical.set_libraries('cuda')
    if arg.mode in ('source','val'):torch.cuda.set_per_process_memory_fraction(.4)
    if arg.mode=='check':print(objective_check())
    elif arg.mode=='val-base':val(True)
    elif arg.mode=='val':val(False)
    elif arg.mode=='source':
        from .data import Source
        source_state=state();predict_source(Source(normalization=source_state['normalization']),source_state)
    else:execute();val(False)
