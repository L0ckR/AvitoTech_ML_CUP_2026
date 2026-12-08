"""CPU-only scores of frozen organic matchers for the same product under own and earlier matched histories."""
from pathlib import Path
import json
import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from ..model import OrganicMatcher
from ..run import WORK as MATCHER,table_and_remap
from ...choice_expert.run import WORK as CHOICE,CUT
from ...choice_expert.data import write
from ...market.graph import RAW_TRAIN,RAW_VAL

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-organic-supervised-adaptation')
SEED=583191


def load(split):
    with np.load(CHOICE/f'{split}.npz') as p:
        fields=['feed','uid','timestamp','hcat','htype','hsource','hist_idx','cand_idx','cat']
        d={k:p[k] for k in fields}
        for k in ['hcat','htype','hsource','hist_idx']:d[k]=d[k][:,:16]
        if split=='val':d['offset']=p['offset']
        else: d['mask']=p['mask']
    return d


def strata(d):
    n=(d['hcat']>=0).sum(1)
    return (d['hcat'][:,0].astype(np.int32)+1)*5+np.digitize(n,[1,4,8,13])


def donors(train,x):
    refs=(train['timestamp']<CUT)&(train['uid']>0)
    row_groups=strata(train); eval_groups=strata(x)
    rng=np.random.default_rng(SEED)
    which=np.full(len(eval_groups),-1,np.int32)
    for key in np.unique(eval_groups):
        i=np.flatnonzero(eval_groups==key)
        j=np.flatnonzero(refs&(row_groups==key))
        if not len(j):continue
        j=j[np.lexsort((train['feed'][j],train['timestamp'][j]))]
        upper=np.searchsorted(train['timestamp'][j],x['timestamp'][i],side='left')
        eligible=upper>0
        i=i[eligible];upper=upper[eligible]
        if not len(i):continue
        choice=(rng.random(len(i))*upper).astype(np.int32)
        same=x['uid'][i]==train['uid'][j[choice]]
        for _ in range(4):
            if not same.any():break
            choice[same]=(choice[same]+1)%upper[same]
            same=x['uid'][i]==train['uid'][j[choice]]
        which[i[~same]]=j[choice[~same]]
    ok=which>=0
    assert np.all(train['timestamp'][which[ok]]<x['timestamp'][ok])
    assert np.all(train['uid'][which[ok]]!=x['uid'][ok])
    return which


def history(d,indices,table,usable=None):
    tensor=lambda k: torch.from_numpy(d[k][indices]).long()
    cat=tensor('hcat');mask=cat>=0
    if usable is not None:mask=mask&torch.from_numpy(usable)[:,None]
    return table[tensor('hist_idx')],cat.clamp_min(0),tensor('htype').clamp_min(0),tensor('hsource').clamp_min(0),mask


def evaluate_split(split,models,train,train_table):
    dest=WORK/f'{split}_scores.npz'
    d=train if split=='train' else load('val')
    if split=='train':tb=train_table
    else:tb,(d['cand_idx'],d['hist_idx'])=table_and_remap(RAW_VAL,d['cand_idx'],d['hist_idx'])
    match=donors(train,d); use=match>=0
    if split=='train':
        rng=np.random.default_rng(821955)
        test_users=np.unique(d['uid'][d['timestamp']<CUT])
        held=np.flatnonzero((d['timestamp']>=CUT)&(d['uid']>0)&~np.isin(d['uid'],test_users))
        held=rng.choice(held,min(16384,len(held)),replace=False)
        order=np.sort(np.r_[np.flatnonzero(d['timestamp']<CUT),held])
        assert (d['timestamp'][order]<CUT).sum()==667555
        n=np.full(len(d['feed']),8);off=np.arange(len(n)+1)*8
    else:
        off=d['offset'];n=np.diff(off);order=np.argsort(n)
    scores=np.zeros((int(off[-1]),3,2),np.float32)
    batch_size=384 if split=='train' else 32
    with torch.inference_mode():
        for a in range(0,len(order),batch_size):
            row=order[a:a+batch_size];v=match[row]
            h=history(d,row,tb);don=history(train,v.clip(min=0),train_table,use[row])
            pos=np.arange(n[row].max()); valid=pos<n[row,None]; idx=np.where(valid,off[row,None]+pos,0)
            ids=d['cand_idx'][row] if split=='train' else d['cand_idx'][idx]
            categories=d['cat'][row] if split=='train' else d['cat'][idx]
            q=tb[torch.from_numpy(ids).long()]
            cat=torch.from_numpy(categories).long().clamp_min(0)
            # Evaluate both histories on exactly the same item vector. Gating later removes unmatched donor contrasts.
            for j,c in enumerate((h,don)):
                sim=F.normalize(q.float(),dim=-1)@F.normalize(c[0].float(),dim=-1).transpose(1,2)
                raw=4*sim.masked_fill(~c[-1][:,None,:],-1).amax(-1)
                s=torch.stack((raw,*(m(m.history(*c),q,cat) for m in models)),dim=-1).numpy()
                scores[idx[valid],:,j]=s[valid]
            if split=='train' and (a//batch_size+1)%400==0: print('Scored production feeds',a+len(row),flush=True)
    if split=='val':
        pred=pl.read_parquet(MATCHER/'predictions.parquet')
        replay={}
        for j,k in enumerate(['raw','real','shuffled']):
            source=pred[k].to_numpy(); err=np.abs(scores[:,j,0]-source)
            corr=np.corrcoef(scores[:,j,0],source)[0,1]
            replay[k]={'max_abs':float(err.max()),'p999_abs':float(np.quantile(err,.999)),'pearson':float(corr)}
            print('Independent GPU export absolute deviations',k,replay[k],flush=True)
            assert np.isfinite(err).all()
        # Recompute one item at a time on the same CPU precision and compare against the batched exporter.
        with torch.inference_mode():
            for feed in np.linspace(0,len(n)-1,48,dtype=int):
                r=np.array([feed]); c=history(d,r,tb)
                for loc in [off[feed],off[feed+1]-1]:
                    q=tb[torch.tensor([[d['cand_idx'][loc]]]).long()]
                    cat=torch.tensor([[d['cat'][loc]]]).long().clamp_min(0)
                    sim=F.normalize(q.float(),dim=-1)@F.normalize(c[0].float(),dim=-1).transpose(1,2)
                    check=[4*sim.masked_fill(~c[-1][:,None,:],-1).amax(-1).item()]
                    check.extend(m(m.history(*c),q,cat).item() for m in models)
                    np.testing.assert_allclose(scores[loc,:,0],check,rtol=3e-4,atol=3e-4)
        replay['independent_CPU_single_candidate_checks']=96
        (HERE/'cpu_export_replay.json').write_text(json.dumps(replay,indent=2)+'\n')
    else: scores=scores.reshape(len(n),8,3,2)
    write(dest,{'scores':scores,'donor_exists':use,'evaluated_feed_indices':order})
    print('Finished',split,'matched',int(use[order].sum()),'of',len(order),flush=True)


def main():
    torch.set_num_threads(5);torch.set_num_interop_threads(1)
    models=[]
    for label in ['real','shuffled']:
        m=OrganicMatcher();m.load_state_dict(torch.load(MATCHER/f'matcher-{label}.pt',weights_only=True,map_location='cpu'))
        m.requires_grad_(False);models.append(m.eval())
    WORK.mkdir(exist_ok=True)
    train=load('train')
    tb,(train['cand_idx'],train['hist_idx'])=table_and_remap(RAW_TRAIN,train['cand_idx'],train['hist_idx'])
    for s in ['train','val']:
        if not (WORK/f'{s}_scores.npz').exists():evaluate_split(s,models,train,tb)


if __name__=='__main__':main()
