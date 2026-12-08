"""Continue the two verified choice experts with equal steps on fresh or repeated production feeds."""
import argparse
import json
import math
import time
import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from ..choice_expert.run import Data,ChoiceExpert,forward,other_in_category,RAW_TRAIN,RAW_VAL,CUT,WORK as OLD
from .data import HERE,WORK


class DeviceData(Data):
    def __init__(self,path,raw,device):
        super().__init__(path,raw,device)
        self.tensors={k:torch.from_numpy(self.d[k]).to(device) for k in
                      ('cand_idx','cat','raw','hist_idx','hcat','htype','hsource','user','slot','maxpos','mask') if k in self.d}

    def get(self,k,idx):
        return self.tensors[k][idx]


def fit(data,tag,seed,nsteps_rows,device):
    rng=np.random.default_rng(seed+39514)
    torch.manual_seed(seed+39514)
    model=ChoiceExpert().to(device)
    model.load_state_dict(torch.load(OLD/f'expert-{seed}.pt',map_location=device,weights_only=True))
    train=np.flatnonzero(data.d['timestamp']<CUT)
    # The old archive visited exactly these rows in all three original epochs.
    if tag=='repeat': assert len(train)==667555
    parts=[rng.permutation(train) for _ in range(math.ceil(nsteps_rows/len(train)))]
    order=np.concatenate(parts)[:nsteps_rows]; del parts
    if tag=='new': assert len(train)==len(order) and len(np.unique(order))==len(train)
    steps=math.ceil(len(order)/512)
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.004)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00035,total_steps=steps,pct_start=.10,div_factor=7,final_div_factor=20)
    stats=np.zeros(3);start=time.monotonic();model.train()
    for j in range(0,len(order),512):
        rows=order[j:j+512];b=torch.as_tensor(rows,device=device)
        buyer,vec,latent,category,intr,pers,offset,mask=forward(model,data,b)
        target=torch.zeros(len(rows),device=device,dtype=torch.long)
        ce=F.cross_entropy((intr+pers+offset).masked_fill(~mask,-1e4),target)
        base=F.cross_entropy((intr+offset).masked_fill(~mask,-1e4),target)
        donor=other_in_category(data.d['cat'][rows,0],rng)
        keep=(donor!=np.arange(len(rows)))&((data.d['uid'][rows]==0)|(data.d['uid'][rows]!=data.d['uid'][rows[donor]]))
        di=torch.as_tensor(donor,device=device);active=torch.as_tensor(keep,device=device)
        counter=model.personal(buyer,vec[di,:1],latent[di,:1],category[di,:1]).squeeze(1)
        identity=(F.softplus(counter-pers[:,0])*active).sum()/active.sum().clamp_min(1)
        loss=ce+.15*base+.18*identity
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();sched.step()
        stats+=torch.stack((ce,base,identity)).detach().cpu().numpy()*len(rows)
        if (j//512+1)%1000==0:print(tag,seed,j+len(rows),'/',len(order),flush=True)
    assert np.isfinite(stats).all()
    torch.save(model.state_dict(),WORK/f'{tag}-{seed}.pt')
    record=dict(seed=seed,arm=tag,updates=steps,rows=len(order),distinct_feeds=len(np.unique(order)),seconds=time.monotonic()-start,
                mean_losses=(stats/len(order)).tolist(),device=str(device),latest_training_timestamp=int(data.d['timestamp'][train].max()))
    (HERE/f'train-{tag}-{seed}.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)


def predict(tag,seeds,split,device):
    raw=RAW_TRAIN.parent/'test' if split=='test' else RAW_VAL
    data=DeviceData(OLD/f'{split}.npz',raw,device)
    d=data.d;off=d['offset'];n=np.diff(off); idx=np.argsort(n)
    for seed in seeds:
        model=ChoiceExpert().to(device)
        model.load_state_dict(torch.load(WORK/f'{tag}-{seed}.pt',map_location=device,weights_only=True))
        model.eval();out=np.zeros((len(d['item']),2),'f4')
        with torch.inference_mode():
            for j in range(0,len(idx),48):
                rows=idx[j:j+48];pos=np.arange(n[rows].max());active=pos<n[rows,None]
                ids=np.where(active,off[rows,None]+pos,0)
                b=torch.as_tensor(rows,device=device); ix=torch.as_tensor(ids,device=device)
                vec,latent=data.item(model,ix);category=data.get('cat',ix).long()
                intr=model.intrinsic(latent,category,data.get('raw',ix))
                pers=model.personal(data.profile(model,b),vec,latent,category)
                out[ids[active]]=torch.stack((intr+pers,intr),dim=-1).cpu().numpy()[active]
        assert np.isfinite(out).all()
        values=dict(feed_id=np.repeat(d['feed'],n),item_id=d['item'])
        if split=='val':values['target']=d['target']
        path=WORK/f'{tag}-{seed}-{split}.parquet';temp=path.with_suffix('.partial')
        pl.DataFrame(dict(**values,direct=out[:,0],intrinsic=out[:,1])).write_parquet(temp)
        temp.replace(path);print('Scored',path,len(out),flush=True)


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--arm',choices=['new','repeat','both'],required=True)
    cli.add_argument('--predict',choices=['val','test']); cli.add_argument('--seeds',nargs='+',type=int,default=[42,666])
    args=cli.parse_args();dev=torch.device('cuda')
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    for arm in (['new','repeat'] if args.arm=='both' else [args.arm]):
        if not args.predict:
            source=WORK/'added.npz' if arm=='new' else OLD/'train.npz'
            data=DeviceData(source,RAW_TRAIN,dev)
            count=json.loads((HERE/'sample.json').read_text())['fit']
            for seed in args.seeds: fit(data,arm,seed,count,dev)
            del data;torch.cuda.empty_cache()
        predict(arm,args.seeds,args.predict or 'val',dev)


if __name__=='__main__': main()
