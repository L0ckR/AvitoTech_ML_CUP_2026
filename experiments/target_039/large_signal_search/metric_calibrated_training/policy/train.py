"""Matched complete-slate trials optimizing PL expected NDCG or softmax CE."""
import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch import nn

from .method import BATCH, DRAWS, EPOCHS, FACTORS, HERE, SEEDS, WORK, getlib, listnet, policy, save, segment_indices

TEACHER=.075
WIDTH=48


class Head(nn.Module):
    def __init__(self,dim,sigma):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(dim,WIDTH),nn.SiLU(),nn.Linear(WIDTH,1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.bound=1.25*sigma

    def forward(self,x):
        return self.bound*torch.tanh(self.layers(x).flatten())


def gradient_ratio(lib,base,y,off,keys,tau):
    groups=np.sort(np.random.default_rng(130719).choice(len(keys),size=384,replace=False))
    idx,local=segment_indices(off,groups)
    _,g=policy(lib,base[idx],y[idx],local,keys[groups],tau,120185,128)
    _,ce=listnet(base[idx].astype('f8'),y[idx],local,tau)
    return float(np.linalg.norm(ce)/np.linalg.norm(g))


def run(lib,data,features,calibration,factor_idx,seed,objective,device):
    tic=time.monotonic()
    sigma,tau,ratio=calibration
    groups=np.flatnonzero(data['fit']); fid=data['f'][data['off'][:-1]][groups]
    rows,off=segment_indices(data['off'],groups)
    y=data['y'][rows];base=data['b'][rows]
    x=torch.from_numpy(features[rows]).to(device)
    torch.manual_seed(seed);model=Head(x.shape[1],sigma).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.01)
    steps=math.ceil(len(groups)/BATCH)*EPOCHS
    rng=np.random.default_rng(seed+21000); k=0; traces=[]; order_hash=hashlib.sha256()
    for epoch in range(EPOCHS):
        order=rng.permutation(len(groups)).astype('i4')
        order_hash.update(order.tobytes())
        total=0.;penalty=0.
        for a in range(0,len(groups),BATCH):
            batch=order[a:a+BATCH];idx,local=segment_indices(off,batch)
            sizes=np.diff(local); weights=np.repeat(1./sizes,sizes)
            residual=model(x[torch.as_tensor(idx,device=device,dtype=torch.long)])
            # Center the penalty, rendering it invariant to additive within-feed shifts.
            result=residual.detach().cpu().numpy()
            adjusted=base[idx].astype('f8')+result
            clean=result-np.repeat(np.add.reduceat(result.astype('f8'),local[:-1])/sizes,sizes)
            if objective=='pl':
                values,gradient=policy(lib,adjusted,y[idx],local,fid[batch],tau,seed*10000+k,DRAWS)
                gradient*=-ratio
            else:
                values,gradient=listnet(adjusted,y[idx],local,tau)
            squared=(weights*clean**2/sigma**2).sum()
            gradient+=2*TEACHER*weights*clean/sigma**2
            lr=.0001+.0003*(1+math.cos(math.pi*k/(steps-1)))/2
            optim.param_groups[0]['lr']=lr
            optim.zero_grad(set_to_none=True)
            residual.backward(torch.as_tensor(gradient/len(batch),dtype=torch.float32,device=device))
            optim.step()
            k+=1;total+=values.sum();penalty+=squared
        traces.append(dict(epoch=epoch+1,native_reward_or_loss=total/len(groups),residual_rms_ratio=math.sqrt(penalty/len(groups))))
        print(f'{objective} T{factor_idx} seed{seed} epoch{epoch+1} {traces[-1]}',flush=True)
    name=f'{objective}-t{factor_idx}-{seed}'
    assert k==steps
    torch.save({n:t.detach().cpu() for n,t in model.state_dict().items()}, WORK/(name+'.pt'))
    delta=np.empty(len(features),'f4');model.eval()
    with torch.no_grad():
        for a in range(0,len(features),32768):
            sl=slice(a,a+32768)
            delta[sl]=model(torch.from_numpy(np.array(features[sl])).to(device)).cpu().numpy()
    n=np.diff(data['off']);st=data['off'][:-1]
    delta=(delta.astype('f8')-np.repeat(np.add.reduceat(delta.astype('f8'),st)/n,n)).astype('f4')
    np.save(WORK/(name+'.npy'),delta)
    assert np.isfinite(delta).all()
    return dict(seed=seed,objective=objective,temp=tau,pl_gradient_scale=ratio,steps=k,epochs=traces,
                schedule_sha256=order_hash.hexdigest(),duration=time.monotonic()-tic,
                checkpoint_sha256=hashlib.sha256((WORK/(name+'.pt')).read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu');args=parser.parse_args()
    device=torch.device(args.device);torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    lib=getlib()
    with np.load(WORK/'data.npz') as archive: data={k:archive[k] for k in archive.files}
    features=np.load(WORK/'features.npy',mmap_mode='r');sigma=json.loads((HERE/'data.json').read_text())['score_rms']
    groups=np.flatnonzero(data['fit']);r,o=segment_indices(data['off'],groups);keys=data['f'][data['off'][:-1]][groups]
    runs={}
    for t,factor in enumerate(FACTORS):
        tau=sigma*factor;ratio=gradient_ratio(lib,data['b'][r],data['y'][r],o,keys,tau)
        for seed in SEEDS:
            for objective in ['pl','listnet']:
                name=f'{objective}-t{t}-{seed}'
                runs[name]=run(lib,data,features,(sigma,tau,ratio),t,seed,objective,device)
                save('training.json',dict(device=str(device),width=WIDTH,teacher=TEACHER,batch=BATCH,pl_draws=DRAWS,
                    temps=FACTORS,seeds=SEEDS,runs=runs))
    for t in range(len(FACTORS)):
        for seed in SEEDS:
            assert runs[f'pl-t{t}-{seed}']['schedule_sha256']==runs[f'listnet-t{t}-{seed}']['schedule_sha256']


if __name__=='__main__':main()
