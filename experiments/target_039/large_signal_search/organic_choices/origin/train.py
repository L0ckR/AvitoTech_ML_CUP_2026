"""Learn which of two actions of the same type and buyer belonged to source 1."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from ..data import CUT
from ..model import OrganicMatcher
from ..run import WORK, CHOICE, RAW_TRAIN, RAW_VAL, table_and_remap


HERE=Path(__file__).resolve().parent
SEED=842217


def matched(data,origin):
    rng=np.random.default_rng(SEED)
    obs=pl.DataFrame({k:data[k] for k in ('uid','cat','ts','item_idx')}).with_columns(
        pl.Series('src',origin['src']),pl.Series('type',origin['etype']),pl.Series('depth',origin['depth'])
    ).with_row_index('row').filter((pl.col('type')==1)&(pl.col('src')>0))
    keys=['uid','cat','ts']
    def subset(cond):
        return obs.filter(cond).select(*keys,'row','depth','item_idx')
    pairs=(subset(pl.col('src')==1).join(subset(pl.col('src')>1),on=keys,suffix='_other')
           .filter(pl.col('item_idx')!=pl.col('item_idx_other'))
           .with_columns((pl.col('depth').cast(pl.Int32)-pl.col('depth_other').cast(pl.Int32)).alias('diff'))
           .with_columns(pl.col('diff').abs().alias('gap')).filter(pl.col('gap').is_between(1,20))
           .sort(*keys,'gap','row','row_other').unique(keys,keep='first',maintain_order=True))
    a,b=pairs['row'].to_numpy(),pairs['row_other'].to_numpy()
    older=np.where(pairs['diff'].to_numpy()>0,a,b)
    h=data['context_idx'][older]
    safe=(h!=data['item_idx'][a,None]).all(1)&(h!=data['item_idx'][b,None]).all(1)
    p=(pairs.with_columns(pl.Series('older',older),pl.Series('rand',rng.random(len(pairs))))
       .filter(pl.Series(safe)).with_columns((pl.col('ts')>=CUT).alias('held'),
          (pl.col('gap')//4).alias('width'),(pl.col('diff')>0).alias('orientation')))
    buckets=['cat','held','width']
    counts=(p.group_by(*buckets,'orientation').len().group_by(buckets)
              .agg(pl.len().alias('present'),pl.min('len').alias('keep')).filter(pl.col('present')==2))
    p=(p.join(counts,on=buckets).sort('rand').with_columns(
        pl.col('rand').cum_count().over(*buckets,'orientation').alias('j'))
       .filter(pl.col('j')<=pl.col('keep')))
    aa,bb=p['row'].to_numpy(),p['row_other'].to_numpy()
    held=p['held'].to_numpy()
    assert not np.intersect1d(data['uid'][aa[held]],data['uid'][aa[~held]]).size
    assert (data['uid'][aa]==data['uid'][bb]).all() and (data['cat'][aa]==data['cat'][bb]).all()
    assert (origin['etype'][aa]==1).all() and (origin['etype'][bb]==1).all()
    assert (origin['src'][aa]==1).all() and (origin['src'][bb]>1).all()
    return (aa,bb,p['older'].to_numpy(),held),dict(potential_pairs=len(pairs),safe=int(safe.sum()),
           retained=len(p),fit=int((~held).sum()),held=int(held.sum()),buyers=int(p['uid'].n_unique()),
           same_group=float(np.mean(data['group'][aa]==data['group'][bb])))


class Origin(nn.Module):
    def __init__(self):
        super().__init__()
        self.match=OrganicMatcher()
        self.quality=nn.Sequential(nn.Linear(128,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,32),nn.GELU(),nn.Linear(32,1))

    def forward(self,h,item,cat):
        intrinsic=self.quality(F.normalize(item.float(),dim=-1)*(128**.5)).squeeze(-1)
        personal=self.match(self.match.history(*h),item,cat)
        return intrinsic+personal,intrinsic


def context(d,rows,vectors,device):
    def get(key):
        return torch.as_tensor(d[key][rows],device=device).long()
    valid=get('context_cat')>=0
    hv=vectors[torch.as_tensor(d['context_idx'][rows]).long()].to(device)
    return hv,get('context_cat').clamp_min(0),get('context_type').clamp_min(0),get('context_source').clamp_min(0),valid


def fit(device):
    with np.load(WORK/'train.npz') as raw, np.load(WORK/'origin.npz') as src:
        d={k:raw[k] for k in ('uid','cat','ts','group','context_idx','context_cat','context_type','context_source','item_idx')}
        (a,b,older,held),audit=matched(d,src)
    train=np.flatnonzero(~held)
    dev=np.flatnonzero(held)
    crows=np.stack((a,b),axis=1)
    d['qcat']=d['cat'][crows]
    d['qidx']=d['item_idx'][crows]
    for k in ('context_idx','context_cat','context_type','context_source'):
        d[k]=d[k][older]
    vectors,(d['qidx'],d['context_idx'])=table_and_remap(RAW_TRAIN,d['qidx'],d['context_idx'])
    arms={}
    for tag in ('real','shuffled'):
        torch.manual_seed(SEED)
        arms[tag]=Origin().to(device)
    rng=np.random.default_rng(SEED)
    signs=rng.choice(np.array([-1,1],np.float32),len(held))
    optim={k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.015) for k,m in arms.items()}
    def batch(p):
        x=vectors[torch.as_tensor(d['qidx'][p]).long()].to(device)
        return context(d,p,vectors,device),x,torch.as_tensor(d['qcat'][p],device=device).long()
    report={'pairs':audit,'epochs':[],'device':str(device),'seed':SEED}
    print(audit,flush=True)
    for epoch in range(3):
        for m in arms.values(): m.train()
        ix=rng.permutation(train)
        for j in range(0,len(ix),512):
            p=ix[j:j+512]
            h,v,c=batch(p)
            for name,m in arms.items():
                # Reproduce the dropout mask independently of the target correspondence.
                torch.manual_seed(SEED+epoch*len(ix)+j)
                direct,_=m(h,v,c)
                delta=direct[:,0]-direct[:,1]
                if name=='shuffled': delta=delta*torch.as_tensor(signs[p],device=device)
                loss=F.softplus(-delta).mean()
                optim[name].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
                optim[name].step()
        for opt in optim.values():
            for pg in opt.param_groups: pg['lr']*=.65
        for m in arms.values(): m.eval()
        with torch.inference_mode():
            counted={k:[] for k in arms}
            for j in range(0,len(dev),512):
                args=batch(dev[j:j+512])
                for name,m in arms.items():
                    scores,_=m(*args)
                    delta=scores[:,0]-scores[:,1]
                    counted[name].append(torch.column_stack(((delta>0).float(),F.softplus(-delta))).cpu().numpy())
            stats={k:np.concatenate(v).mean(0,dtype=float).tolist() for k,v in counted.items()}
        report['epochs'].append(stats)
        print('Origin epoch',epoch+1,stats,flush=True)
    for k,m in arms.items(): torch.save(m.state_dict(),WORK/f'origin-{k}.pt')
    (HERE/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    return arms


def export(arms,device):
    with np.load(CHOICE/'val.npz') as raw:
        d={k:raw[k] for k in ('cand_idx','cat','feed','item','target','offset')}
        for k,src in zip(('context_idx','context_cat','context_type','context_source'),('hist_idx','hcat','htype','hsource')):
            d[k]=raw[src][:,:16]
    vectors,(d['cand_idx'],d['context_idx'])=table_and_remap(RAW_VAL,d['cand_idx'],d['context_idx'])
    off=d['offset'];sizes=np.diff(off);order=np.argsort(sizes)
    out={k:np.empty(len(d['item']),np.float32) for k in ('real','shuffled','real_personal','shuffled_personal')}
    with torch.inference_mode():
        for j in range(0,len(order),48):
            rows=order[j:j+48]; pos=np.arange(sizes[rows].max()); active=pos<sizes[rows,None]
            ix=np.where(active,off[rows,None]+pos,0)
            h=context(d,rows,vectors,device)
            v=vectors[torch.as_tensor(d['cand_idx'][ix]).long()].to(device)
            cat=torch.as_tensor(d['cat'][ix],device=device).long()
            for k,m in arms.items():
                direct,intrinsic=m(h,v,cat)
                out[k][ix[active]]=direct.cpu().numpy()[active]
                out[k+'_personal'][ix[active]]=(direct-intrinsic).cpu().numpy()[active]
    assert all(np.isfinite(s).all() for s in out.values())
    pl.DataFrame(dict(feed_id=np.repeat(d['feed'],sizes),item_id=d['item'],target=d['target'],**out)).write_parquet(WORK/'origin-scores.parquet')


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    export(fit(dev),dev)
