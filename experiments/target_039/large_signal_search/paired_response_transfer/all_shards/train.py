import hashlib
import json
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from .prepare import HERE,WORK
from ...full_list_sampling.train import Scorer,load_source,weights_for,predict,BATCH,EPOCHS


def train_one(data,ratio,arm,seed):
    x,position,rows,neg,mean,dev=data
    torch.manual_seed(seed)
    model=Scorer(mean,dev).cuda()
    optimizer=torch.optim.AdamW([{'params':[p for k,p in model.named_parameters() if k!='position.weight'],'lr':.001},
                                 {'params':model.position.parameters(),'lr':.007,'weight_decay':0}],
                                weight_decay=.001,fused=True)
    steps=0;hist=[];start=time.monotonic()
    for epoch in range(EPOCHS):
        order=np.random.default_rng(seed+epoch).permutation(len(rows)).astype('i4')
        digest=hashlib.sha256(order.tobytes()).hexdigest()
        order=torch.from_numpy(order).cuda()
        total_loss=torch.zeros((),device='cuda')
        for j in range(0,len(order),BATCH):
            batch=order[j:j+BATCH];ix=rows[batch];valid=ix[:,1:]>=0;safe=ix.clamp_min(0)
            wt=weights_for(neg[batch],valid,'importance')
            if arm!='ordinary':
                wt=wt*ratio[batch,:,0 if arm=='weighted' else 1].float()
            step_fraction=steps/max(1,EPOCHS*math.ceil(len(rows)/BATCH)-1)
            lr=.15+.85*(1+math.cos(math.pi*step_fraction))/2
            for group,rate in zip(optimizer.param_groups,(.001,.007)):
                group['lr']=rate*lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                s=model(x[safe])+model.position(position[safe].long()).squeeze(-1)
            loss=(F.softplus(s[:,1:]-s[:,:1])*wt).sum(1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            total_loss+=loss.detach()*len(batch);steps+=1
        hist.append(dict(order_sha256=digest,loss=float(total_loss.cpu())/len(rows)))
    torch.save(model.state_dict(),WORK/f'{arm}-{seed}.pt')
    predict(model,'val',WORK/f'{arm}-{seed}-val.npy',torch.device('cuda'))
    print(seed,arm,steps,flush=True)
    return dict(history=hist,steps=steps,seconds=time.monotonic()-start,feeds=len(rows))


def main():
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    data=load_source(torch.device('cuda'))
    weights=np.concatenate([np.load(WORK/(p+'-weights.npy'),mmap_mode='r') for p in ('old','added')])
    assert len(data[2])==len(weights)
    ratios=torch.from_numpy(weights).cuda();del weights
    report={}
    for seed in (42,666):
        report[str(seed)]={}
        for arm in ('ordinary','weighted','shuffled'):
            report[str(seed)][arm]=train_one(data,ratios,arm,seed)
        assert len({tuple(x['order_sha256'] for x in a['history']) for a in report[str(seed)].values()})==1
        (HERE/'training.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
