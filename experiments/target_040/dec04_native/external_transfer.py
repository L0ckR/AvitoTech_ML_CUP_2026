"""Fit the FDX transformer to externally supplied soft rankings on separate test buyers."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import polars as pl
import torch

from avito_ranker.data.loader import load_split
from avito_ranker.model import Checkpoint, build_ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.training.predict import predict

from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_token_distill.distill import rank_stats
from ..fdx_pilot import blend, verify
from ..fdx_pilot.train import write_array

OUT=HOST/'dec04_native/warm-external'
TARGET=HOST/'dec04_token_distill'
SOURCE=C/'fdx-pilot-all'
SEED=11473
SCHEDULE=(2048,8192)
STATES=(0,*SCHEDULE)
THREADS=3


def distill_loss(score,target,mask):
    count=mask.sum(1,keepdim=True)
    zeroed=(score-(score*mask).sum(1,keepdim=True)/count)*mask
    scale=(zeroed.square().sum(1,keepdim=True)/count).clamp(min=.01).sqrt()
    normalized=zeroed/scale
    t=target.masked_fill(~mask,-1e4)
    student=normalized.masked_fill(~mask,-1e4)
    # Give the first few places additional weight alongside the full-rank regression.
    prob=torch.softmax(t/.65,dim=1)
    cross=-(prob*torch.log_softmax(student/.65,dim=1)).sum(1)
    err=((normalized-target).square()*mask).sum(1)/count[:,0]
    return (err+.35*cross).mean()

def agreement(score,target,sizes):
    result=rank_stats(score,target,sizes)
    starts=np.cumsum(sizes)-sizes
    norm=score.astype('f8')
    norm-=np.repeat(np.add.reduceat(norm,starts)/sizes,sizes)
    norm/=np.repeat(np.sqrt(np.add.reduceat(norm*norm,starts)/sizes).clip(1e-5),sizes)
    del result['rmse']
    result['within_feed_z_rmse']=float(np.sqrt(np.mean((norm-target)**2)))
    return result

def train(data, model, donor, fit):
    ids=np.random.default_rng(SEED).permutation(fit)[:max(SCHEDULE)]
    torch.manual_seed(SEED)
    optimizer=torch.optim.AdamW(model.parameters(),lr=8e-5,weight_decay=.025)
    previous=0
    for end in SCHEDULE:
        filename=OUT/f'step-{end}.pt'
        model.train()
        if filename.exists():
            saved=torch.load(filename,map_location='cpu',weights_only=True)
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
        else:
            batches=data.plan_batches(ids[previous:end],4096,64,True,np.random.default_rng(SEED+end))
            for i,group in enumerate(batches):
                batch=data.gather(group)
                dense=model.dense_features(batch)
                with torch.autocast('cpu',dtype=torch.bfloat16):
                    score=model(batch,dense)
                loss=distill_loss(score.float(),donor[batch.candidate_row],batch.candidate_mask)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                if i%20==0 or i+1==len(batches):
                    if not torch.isfinite(norm).item():raise ValueError('Nonfinite gradient')
                    print(end,i+1,len(batches),float(loss.detach()),flush=True)
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict()),OUT/'state.tmp')
            (OUT/'state.tmp').replace(filename)
        previous=end


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(THREADS)
    cp=torch.load(SOURCE/'fdx.pt',map_location='cpu',weights_only=True)
    init=Checkpoint(RankerConfig.from_dict(cp['config']),cp['model'])
    model=build_ranker(init)
    history=cp['max_history']
    test=load_split('test',init.config.view,'cpu',history)
    vtab,vo,vn,vg=layout('val')
    tab,off,n,g=layout('test')
    with np.load(TARGET/'test-buyer-partition.npz') as s:
        fit,dev,held=[np.flatnonzero(s[k]) for k in ('train','dev','held')]
        np.testing.assert_array_equal(tab['feed_id'].to_numpy(),s['feed_id'])
    users=tab['user_id'].to_numpy()
    forbidden=np.r_[users[dev],users[held],vtab['user_id'].to_numpy()]
    if np.isin(users[fit],forbidden[forbidden>0]).any():raise ValueError('Buyer overlap')
    y=np.load(TARGET/'donors.npy').mean(1).astype('f4')
    assert y.shape==(test.n_candidates,) and np.isfinite(y).all()
    train(test,model,torch.from_numpy(y),fit)
    # Determine the stopping point on agreement with external ranks on unseen test buyers.
    # The local validation click labels are first read after this decision.
    dev_rows=np.isin(g,dev)
    report=dict(source_checkpoint=str(SOURCE/'fdx.pt'),historical_pretrain_feeds=3151208,
                new_train_click_feeds=0,test_teacher_feeds=max(SCHEDULE),teacher_dev_feeds=len(dev),
                teacher_held_feeds=len(held),selection='maximum dev per-feed Spearman',dev={})
    for k in STATES:
        model.load_state_dict(init.state if k==0 else torch.load(OUT/f'step-{k}.pt',map_location='cpu',weights_only=True)['model'])
        score=predict(model,test,dev,max_candidates=4096,max_feeds=64)[dev_rows]
        report['dev'][k]=agreement(score,y[dev_rows],n[dev])
        print('dev',k,report['dev'][k],flush=True)
    k=max(STATES,key=lambda z:report['dev'][z]['spearman'])
    report['selected']=k
    model.load_state_dict(init.state if k==0 else torch.load(OUT/f'step-{k}.pt',map_location='cpu',weights_only=True)['model'])
    score=predict(model,test,max_candidates=4096,max_feeds=64)
    write_array(OUT/'source-test.npy',score)
    rr=np.isin(g,held)
    report['held']=agreement(score[rr],y[rr],n[held])
    del test
    val=load_split('val',init.config.view,'cpu',history)
    v=predict(model,val,max_candidates=4096,max_feeds=64)
    write_array(OUT/'source-val.npy',v)
    keys=np.column_stack([vtab['feed_id'].to_numpy()[vg],np.load(blend.FLAT/'val/cand_item_id.npy')])
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),vtab,vg,keys)
    official,signature=validation.organizer_scorer(C/'baseline.zip')
    ts=vtab['timestamp'].to_numpy()
    report['official']=signature; report['scores']={}
    for name,p in [('fdx',np.load(SOURCE/'fdx-val.npy')),('selected',v)]:
        frame=lab.select('feed_id','target').with_columns(pl.Series('score',p))
        report['scores'][name]={key:float(official(frame.filter(mask[vg]))['ndcg']) for key,mask in
            [('all',np.full(len(vn),True)),('early',(ts>validation.FIT_END)&(ts<=validation.TUNE_END)),('late',ts>validation.TUNE_END)]}
    (OUT/'results.tmp').write_text(json.dumps(report,indent=2)+'\n')
    (OUT/'results.tmp').replace(OUT/'results.json')
    print(report,flush=True)


if __name__=='__main__':main()
