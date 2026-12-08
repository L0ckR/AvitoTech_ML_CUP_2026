"""Cache frozen choice-expert-42 matching states, catalogue vectors and original five fields."""
import argparse
import json
import numpy as np
import polars as pl
import torch
from ..choice_expert.model import ChoiceExpert
from ..choice_expert.run import WORK as CHOICE
from ..organic_choices.run import table_and_remap
from ..market.graph import RAW_TRAIN,RAW_VAL
from .data import WORK,INVENTORY

ROLES=('p','q','r','out')
RAW=['f1','f2','f3','f4','f5']


def numeric():
    t=pl.read_parquet(WORK/'triples.parquet').sort('feed_id')
    keys=pl.concat([t.select('feed_id',pl.col(role+'_item_id').alias('item_id'),pl.lit(k).alias('role'))
                        for k,role in enumerate(ROLES)])
    result=[]
    for path in json.loads(INVENTORY.read_text()).values():
        z=(pl.scan_parquet(path).select('feed_id','item_id',*RAW).filter(pl.col('feed_id').is_in(t['feed_id'].implode()))
            .explode('item_id',*RAW).collect().join(keys,on=['feed_id','item_id']))
        result.append(z)
    z=pl.concat(result).sort('feed_id','role')
    assert len(z)==4*len(t) and np.array_equal(t['feed_id'].to_numpy(),z['feed_id'].to_numpy()[::4])
    x=z.select(RAW).to_numpy().reshape(len(t),4,5).astype('f4')
    assert np.isfinite(x).all()
    np.save(WORK/'numbers.npy',x)


def encode(split,device):
    source=split=='train'
    path=WORK/'train.npz' if source else CHOICE/'val.npz'
    raw=RAW_TRAIN if source else RAW_VAL
    with np.load(path) as d:data={k:d[k] for k in d.files if k not in ('target','slot')}
    if source:data['raw']=np.load(WORK/'numbers.npy')
    index=data['idx'] if source else data['cand_idx']
    vec,(hist,idx)=table_and_remap(raw,data['hist_idx'],index)
    vec=vec.to(device)
    m=ChoiceExpert().to(device);m.load_state_dict(torch.load(CHOICE/'expert-42.pt',map_location=device,weights_only=True))
    m.eval()
    capture=[]
    hook=m.interest[0].register_forward_pre_hook(lambda module,inputs:capture.append(inputs[0]))
    off=data.get('offset')
    n=np.full(len(hist),4) if source else np.diff(off)
    order=np.arange(len(hist)) if source else np.argsort(n)
    out=None
    def to(x):return torch.as_tensor(x,device=device)
    with torch.inference_mode():
        block=256 if source else 48
        for a in range(0,len(order),block):
            rows=order[a:a+block]; pos=np.arange(n[rows].max());valid=pos<n[rows,None]
            if source:
                ix=4*rows[:,None]+pos; item=idx[rows]; cats=np.repeat(data['cat'][rows,None],4,1); rawv=data['raw'][rows]
            else:
                ix=np.where(valid,off[rows,None]+pos,0);item=idx[ix];cats=data['cat'][ix];rawv=data['raw'][ix]
            hc,ht,hs=[to(data[k][rows]).long() for k in ('hcat','htype','hsource')]
            buy=m.buyer(to(data['user'][rows]),vec[to(hist[rows]).long()],hc.clamp_min(0),ht.clamp_min(0),hs.clamp_min(0),hc>=0)
            v,l=m.items(vec[to(item).long()]);cat=to(cats).long();nf=to(rawv).float()
            p=m.personal(buy,v,l,cat); head=capture.pop()
            intr=m.intrinsic(l,cat,nf)
            x=torch.cat([head,l,m.category(cat),(nf-.5)*3,.5*torch.logit(nf.clamp(.01,.99)),p[:,:,None],intr[:,:,None]],dim=-1)
            if out is None:out=np.lib.format.open_memmap(WORK/f'features-{split}.npy',mode='w+',dtype='f2',shape=(int(n.sum()),x.shape[-1]))
            out[ix[valid]]=x.cpu().numpy()[valid]
    hook.remove();out.flush()
    print('encoded',split,out.shape,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--numeric',action='store_true');a=p.parse_args()
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    if a.numeric:numeric()
    else:
        for split in ('train','val'):encode(split,torch.device(a.device))
