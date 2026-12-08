"""Conditional R02 on matched well-reached and comparison source full slates."""
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .. import train as parent
from .stage import HERE, WORK, Source

ARMS=('reached','matched','shuffled')
SEED=72143
MICRO=4
STEP=32


def schedule(src):
    # Pairs remain aligned across arms. A balanced sign is assigned separately in each category stratum.
    rng=np.random.default_rng(SEED); n=len(src.rosters['reached'])
    sizes=np.maximum(src.sizes['reached'].max(1),src.sizes['matched'].max(1))
    order=rng.permutation(n); order=order[np.argsort(sizes[order],kind='stable')]
    for i in range(0,n,128):rng.shuffle(order[i:i+128])
    batches=order.reshape(-1,STEP);rng.shuffle(batches,axis=0)
    signs=np.ones(n,'f4');first=len(np.load(WORK/'early-reached-same.npz')['roster'])
    for rows in [np.arange(first),np.arange(first,n)]:signs[rng.choice(rows,len(rows)//2,replace=False)]=-1
    assert np.array_equal(np.sort(batches.ravel()),np.arange(n))
    return batches, signs


def fit(arm,p,src,plan,sign):
    model=parent.canonical.model_from(p,'cuda').train()
    teacher=parent.canonical.model_from(p,'cuda').eval()
    opt=torch.optim.AdamW(model.parameters(),lr=parent.LR,weight_decay=.01,fused=True)
    hist=[]; started=time.monotonic()
    used='reached' if arm=='shuffled' else arm
    for step,rows in enumerate(plan):
        opt.zero_grad(set_to_none=True)
        lossstats=torch.zeros(3,device='cuda')
        for j,ix in enumerate(np.split(rows,STEP//MICRO)):
            b,s=src.batch(used,ix);b=parent.cuda(b);s=s.long().cuda()
            with torch.no_grad():base=teacher(b)
            torch.manual_seed(5200000+step*(STEP//MICRO)+j)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(b)
            choice=parent.loss_step(parent.chosen(logits,s),'shuffled' if arm=='shuffled' else 'real',torch.from_numpy(sign[ix]).cuda())
            anchor=parent.anchor(logits,base,b['candidate_padding'])
            loss=choice+parent.PENALTY*anchor
            (loss*(len(ix)/STEP)).backward()
            lossstats+=torch.stack([choice.detach(),anchor.detach(),loss.detach()])*(len(ix)/STEP)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();hist.append([*lossstats.tolist(),float(norm)])
        if (step+1)%32==0:print('TRAIN',arm,step+1,len(plan),round(time.monotonic()-started,1),flush=True)
    weights={k:v.detach().cpu() for k,v in model.state_dict().items()}
    assert all(not torch.equal(v,p['state_dict'][k]) for k,v in weights.items())
    path=WORK/(arm+'.pt');tmp=path.with_suffix('.partial');torch.save(weights,tmp);tmp.replace(path)
    parent.record(HERE/(arm+'-training.json'),dict(weights_sha256=parent.hashfile(path),
        rows=len(plan.ravel()),steps=len(plan),roster_sha256=parent.bytesum(src.rosters[used]),
        elapsed=time.monotonic()-started,training_metrics=['choice_loss','anchor','sum','grad_norm'],training_history=hist))


@torch.inference_mode()
def scores(p):
    d,_=parent.canonical.prepare_validation(p);d.set_normalization(p['normalization'])
    keys=d.keys.select(parent.KEYS).with_row_index('row').sort(parent.KEYS)
    assert len(keys)==1389971 and len(d)==14423 and not keys.select(parent.KEYS).is_duplicated().any()
    folds=pl.read_parquet(parent.WORK/'base-val.parquet');assert folds.select(parent.KEYS).equals(keys.select(parent.KEYS))
    out={k:np.full(len(keys),np.nan,'f4') for k in ARMS};models={}
    for arm in ARMS:
        m=parent.canonical.model_from(p,'cuda');m.load_state_dict(torch.load(WORK/(arm+'.pt'),weights_only=True,map_location='cpu'));models[arm]=m.eval()
    frozen=parent.canonical.model_from(p,'cuda').eval()
    sizes=np.diff(d.offsets);history=np.diff(d.history_offsets);order=np.lexsort((sizes,history//32,sizes//32))
    base_original=np.empty(len(keys),'f4');base_original[keys['row'].to_numpy()]=folds['base'].to_numpy()
    errors=[]; begun=time.monotonic()
    for i in range(0,len(order),16):
        rr=order[i:i+16];batch=parent.cuda(parent.canonical.device_batch([d[int(k)] for k in rr],'cpu'))
        rows=np.concatenate([np.arange(d.offsets[j],d.offsets[j+1]) for j in rr])
        keep=~batch['candidate_padding']
        for arm,m in models.items():out[arm][rows]=m(batch)[keep].float().cpu().numpy()
        if i%1024==0 or i+16>=len(order):
            errors.append(np.max(abs(frozen(batch)[keep].float().cpu().numpy()-base_original[rows])))
            print('VAL',i,round(time.monotonic()-begun,1),flush=True)
    assert all(np.isfinite(v).all() for v in out.values()) and max(errors)<.0001
    for arm in ARMS:folds=folds.with_columns(pl.Series(arm,out[arm][keys['row'].to_numpy()]))
    dest=WORK/'values-val.parquet';parent.parquet(dest,folds)
    parent.record(HERE/'validation-inference.json',dict(path=str(dest),sha256=parent.hashfile(dest),rows=len(keys),feeds=len(d),
        precision='native FP32, TF32 disabled',columns=folds.columns,sampled_frozen_max_absolute_error=float(max(errors)),
        base_parquet_sha256=parent.hashfile(parent.WORK/'base-val.parquet'),elapsed=time.monotonic()-begun,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_process_limit=.28))


def run():
    assert Path('/tmp/avito-r02-recipient/real-logits.parquet').stat().st_size>1000000
    deadline=time.monotonic()+900
    while not (WORK/'ready.json').is_file():
        if time.monotonic()>deadline:raise TimeoutError('source has not been published')
        time.sleep(2)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.28,0)
    parent.canonical.set_libraries('cuda')
    p=parent.state();src=Source(p['normalization'])
    plan,sign=schedule(src)
    np.savez(WORK/'schedule.npz',indices=plan,sham_sign=sign)
    proto=dict(source_checkpoint_sha256=parent.WEIGHT_HASH,same_init_all_arms=True,identical_step_order_and_dropout_seeds=True,
               arms=list(ARMS),rows_per_arm=int(plan.size),steps=len(plan),effective_batch=STEP,micro_batch=MICRO,
               learning_rate=parent.LR,teacher_anchor=parent.PENALTY,weight_decay=.01,training_passes=1,
               shuffle_seed=SEED,schedule_sha256=parent.hashfile(WORK/'schedule.npz'),
               roster_sha256={k:parent.bytesum(v) for k,v in src.rosters.items()},gpu_limit=.28,
               source_match=json.loads((HERE/'matching.json').read_text()),loss=parent.objective_check())
    parent.record(HERE/'training-protocol.json',proto)
    for arm in ARMS:
        r=HERE/(arm+'-training.json');path=WORK/(arm+'.pt')
        if r.exists() and path.exists() and json.loads(r.read_text())['weights_sha256']==parent.hashfile(path):continue
        fit(arm,p,src,plan,sign);torch.cuda.empty_cache()
    scores(p)


if __name__=='__main__':run()
