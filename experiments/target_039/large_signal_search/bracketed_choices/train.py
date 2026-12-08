"""Train a neural correction to frozen native r02 on genuine, position-balanced choices."""
import argparse
import json
import math
import time
import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from .data import HERE,WORK
from ..choice_expert.run import WORK as CHOICE
from experiments.neural_fulltrain_20261117.compare import digest

SEED=872355
ARMS=('bracket','ordinary','permuted')


class Correction(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.12),
                 nn.Linear(128,48),nn.LayerNorm(48),nn.GELU(),nn.Linear(48,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        return 3*torch.tanh(self.net(x).squeeze(-1)/3)


def summary(base,delta,mask,neg):
    b=base[mask];d=delta[mask]
    if not len(b):return {'n':0}
    def compute(a):
        m=.5*(a[:,0]+a[:,2])-a[:,neg]
        return np.column_stack([a[:,0]>a[:,neg],a[:,2]>a[:,neg]]),m
    original,bo=compute(b);pred,dp=compute(b+d)
    failed=(~original).sum(1)
    return {'n':len(b),'base_above_middle':float(original.mean()),'new_above_middle':float(pred.mean()),
            'base_success_centered':float((bo>0).mean()),'new_success_centered':float((dp>0).mean()),
            'base_logloss':float(np.logaddexp(0,-bo).mean()),'new_logloss':float(np.logaddexp(0,-dp).mean()),
            'baseline_failures_in_both':int((failed==2).sum()),'baseline_failures_in_one':int((failed==1).sum()),
            'baseline_failures_in_neither':int((failed==0).sum()),'pairs_fixed':int((~original&pred).sum()),
            'pairs_broken':int((original&~pred).sum()),'repaired_both_initially_below':int(((failed==2)&pred.all(1)).sum()),
            'net_corrected_margins':int(((bo<=0)&(dp>0)).sum()-((bo>0)&(dp<=0)).sum())}


def inference(model,x,device):
    model.eval();parts=[]
    with torch.inference_mode():
        for a in range(0,len(x),4096):
            batch=np.array(x[a:a+4096],dtype='f4')
            parts.append(model(torch.as_tensor(batch,device=device)).cpu().numpy())
    return np.concatenate(parts)


def main(device):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    with np.load(WORK/'train.npz') as p:d={k:p[k] for k in ('feed','uid','held','deep','equal_f2','cat','gap')}
    with np.load(WORK/'r02-source.npz') as p:
        bf=p['feed'];base=p['logits']
    assert len(bf)==len(np.unique(bf)) and np.array_equal(np.sort(bf),d['feed'])
    base=base[np.argsort(bf)].astype('f4')
    assert base.shape==(len(bf),4) and np.isfinite(base).all()
    x=np.load(WORK/'features-train.npy',mmap_mode='r');dim=x.shape[-1]
    x=x.reshape(len(bf),4,dim);assert x.shape[:2]==base.shape
    fit=np.flatnonzero(~d['held']);held=np.flatnonzero(d['held'])
    assert not np.intersect1d(d['uid'][fit],d['uid'][held]).size
    mu=x[fit].mean((0,1),dtype='f4');sd=x[fit].std((0,1),dtype='f4').clip(.02)
    # Input standardization is estimated only from early production buyers.
    class Standardized(nn.Module):
        def __init__(self):
            super().__init__();self.register_buffer('mean',torch.from_numpy(mu));self.register_buffer('std',torch.from_numpy(sd))
            self.head=Correction(dim)
        def forward(self,v):
            return self.head(((v-self.mean)/self.std).clamp(-8,8))
    rng=np.random.default_rng(SEED)
    signs=np.ones(len(bf),'f4')
    strata=d['cat']*24+d['gap']*2+d['deep'].astype(int)
    for z in np.unique(strata[fit]):
        rows=fit[strata[fit]==z]
        signs[rng.permutation(rows)[:len(rows)//2]]=-1
    models={};opt={};sch={};batch=384
    num_steps=3*math.ceil(len(fit)/batch)
    for arm in ARMS:
        torch.manual_seed(SEED);models[arm]=Standardized().to(device)
        opt[arm]=torch.optim.AdamW(models[arm].parameters(),lr=.0007,weight_decay=.02)
        sch[arm]=torch.optim.lr_scheduler.CosineAnnealingLR(opt[arm],T_max=num_steps,eta_min=.00007)
    record={'fit_rows':len(fit),'held_rows':len(held),'native_source_sha256':digest(WORK/'r02-source.npz'),
            'source_keys_sha256':digest(WORK/'triples.parquet'),'choice_weights_sha256':digest(CHOICE/'expert-42.pt'),
            'seed':SEED,'epochs':3,'batch':batch,'device':str(device),'train_loss':[]}
    for epoch in range(3):
        order=rng.permutation(fit);loss_sum={k:0 for k in ARMS};st=time.monotonic()
        for m in models.values():m.train()
        for start in range(0,len(order),batch):
            b=order[start:start+batch]
            xx=torch.tensor(x[b],device=device,dtype=torch.float32)
            anchor=torch.as_tensor(base[b],device=device); sign=torch.as_tensor(signs[b],device=device)
            state=torch.random.get_rng_state();gpu=torch.cuda.get_rng_state() if device.type=='cuda' else None
            for arm in ARMS:
                torch.random.set_rng_state(state)
                if gpu is not None:torch.cuda.set_rng_state(gpu)
                neg=3 if arm=='ordinary' else 1
                corr=models[arm](xx);rank=anchor+corr
                margin=.5*(rank[:,0]+rank[:,2])-rank[:,neg]
                if arm=='permuted':margin=sign*margin
                loss=F.softplus(-margin).mean()+.004*((corr-corr.mean(1,keepdim=True))**2).mean()
                opt[arm].zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(models[arm].parameters(),2.)
                opt[arm].step();sch[arm].step()
                loss_sum[arm]+=float(loss.detach())*len(b)
        tick={k:v/len(fit) for k,v in loss_sum.items()}
        record['train_loss'].append(tick);print('Bracket epoch',epoch+1,round(time.monotonic()-st,1),tick,flush=True)
    table=pl.read_parquet(WORK/'triples.parquet').sort('feed_id')
    both_reached=(table['out_pos'].to_numpy()[held]<=table['last_positive'].to_numpy()[held])
    both_group=table['external_f2'].to_numpy()[held]
    record['held_by_arm']={}
    for arm,m in models.items():
        torch.save(m.state_dict(),WORK/f'{arm}.pt')
        dx=inference(m,x[held],device);baseheld=base[held];deep=d['deep'][held];equal=d['equal_f2'][held]
        record['held_by_arm'][arm]={tag:summary(baseheld,dx,mask,neg) for tag,mask,neg in [
            ('bracket',np.ones(len(held),bool),1),('deeper_positive',deep,1),('same_f2',equal,1),
            ('deeper_and_same_f2',deep&equal,1),('deeper_same_f2_all_four',deep&equal&both_group,1),
            ('reached_both_negatives_bracket',both_reached,1),('reached_both_negatives_ordinary',both_reached,3),('distance_at_most_three',d['gap'][held]<=3,1),
            ('ordinary',np.ones(len(held),bool),3)]}
    (WORK/'training.json').write_text(json.dumps(record,indent=2)+'\n')
    val=np.load(WORK/'features-val.npy',mmap_mode='r')
    with np.load(CHOICE/'val.npz') as p:
        frame=pl.DataFrame({'feed_id':np.repeat(p['feed'],np.diff(p['offset'])),'item_id':p['item'],'target':p['target']})
    assert len(frame)==len(val)
    for arm,m in models.items():
        s=inference(m,val,device); assert np.isfinite(s).all()
        frame=frame.with_columns(pl.Series(arm,s))
    frame.sort('feed_id','item_id').write_parquet(WORK/'validation.parquet')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True,choices=['cpu','cuda'])
    main(torch.device(p.parse_args().device))
