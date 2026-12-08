"""Matched student training; teacher signals can enter only through probability targets."""
import time

import numpy as np
import torch
from torch.nn import functional as F

from .stage import T,SEED,WORK,PARENT,OFFICIAL,save
from ..fit import measures
from .....input_information.sequence_negatives.choice_pilot.train import Model

ARMS=('hard','real','sham')
EPOCHS=4
BATCH=80


def normalized(x,mean,sd):
    xt=torch.empty(x.shape,dtype=torch.float32)
    for start in range(0,len(x),40000):
        block=np.clip((x[start:start+40000]-mean)/sd,-6,6)
        xt[start:start+len(block)]=torch.from_numpy(block)
    return xt


def logprob(scores,groups,top,n):
    exp=(scores-top[groups]).exp()
    den=scores.new_zeros(n).scatter_add_(0,groups,exp)
    return scores-top[groups]-den.log()[groups]


def menu_indices(off,menus):
    sizes=np.diff(off)[menus];ptr=np.r_[0,sizes.cumsum()]
    group=np.repeat(np.arange(len(menus)),sizes)
    rows=np.arange(ptr[-1])+np.repeat(off[menus]-ptr[:-1],sizes)
    return rows,group


@torch.inference_mode()
def predict(model,x,cat,device):
    model.eval();scores=[]
    for lo in range(0,len(x),12000):
        scores.append(model(x[lo:lo+12000].to(device),cat[lo:lo+12000].to(device)).cpu().numpy())
    return np.concatenate(scores)


def one(arm,x,c,hard,teacher,off,fit,hids,xh,ch,xv,cv,device):
    torch.manual_seed(SEED)
    model=Model().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    rng=np.random.default_rng(SEED)
    record=[];steps=0;t0=time.monotonic()
    for ep in range(EPOCHS):
        model.train();shuffled=rng.permutation(fit)
        loss_sums=0.;count=0
        for start in range(0,len(fit),BATCH):
            menus=shuffled[start:start+BATCH];rows,group=menu_indices(off,menus)
            rr=torch.from_numpy(rows);groups=torch.from_numpy(group).to(device)
            score=model(x[rr].to(device),c[rr].to(device))
            maximum=score.new_full((len(menus),),-float('inf')).scatter_reduce_(0,groups,score.detach(),reduce='amax')
            logp=logprob(score,groups,maximum,len(menus))
            hard_loss=-logp[hard[rr].to(device)].sum()/len(menus)
            if teacher is None:loss=hard_loss
            else:
                lsoft=logprob(score/T,groups,maximum/T,len(menus))
                distill=-(teacher[rr].to(device)*lsoft).sum()/len(menus)
                loss=.5*hard_loss+.5*T*T*distill
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            loss_sums+=float(loss.detach())*len(menus);count+=len(menus);steps+=1
        record.append(loss_sums/count)
        print(arm,'epoch',ep+1,record[-1],round(time.monotonic()-t0,1),flush=True)
    torch.save(dict(state=model.to('cpu').state_dict()),WORK/(arm+'.pt'))
    model.to(device)
    held=predict(model,xh,ch,device);val=predict(model,xv,cv,device)
    np.save(WORK/('held-'+arm+'.npy'),held)
    np.save(WORK/('val-'+arm+'.npy'),val)
    sz=np.diff(off)[hids];ptr=np.r_[0,sz.cumsum()];gp=np.repeat(np.arange(len(sz)),sz)
    idx=np.flatnonzero(np.repeat(np.isin(np.arange(len(off)-1),hids),np.diff(off)))
    metrics=measures(held,ptr,gp,hard.numpy()[idx])
    print(arm,'held',metrics,flush=True)
    return dict(loss=record,steps=steps,held=metrics,seconds=time.monotonic()-t0)


def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    raw=np.load(WORK/'X.npy',mmap_mode='r');cat=np.load(WORK/'cat.npy',mmap_mode='r')
    off=np.load(PARENT/'offset.npy');roster=np.load(PARENT/'roster.npy');fit=np.flatnonzero(roster[:,7]==1);hold=np.flatnonzero(roster[:,7]==2)
    hard=torch.from_numpy(np.load(PARENT/'label.npy').astype(bool));sizes=np.diff(off)
    grid=np.arange(0,len(raw),17);grid=grid[np.repeat(roster[:,7]==1,sizes)[grid]]
    mean=raw[grid].mean(0,dtype='f8').astype('f4');sd=np.maximum(raw[grid].std(0,dtype='f8'),.03).astype('f4')
    np.savez(WORK/'normalization.npz',mean=mean,sd=sd)
    x=normalized(raw,mean,sd);c=torch.from_numpy(cat.astype('i8'))
    ih=np.flatnonzero(np.repeat(roster[:,7]==2,sizes));xh=x[ih];ch=c[ih]
    xv=normalized(np.load(OFFICIAL/'val-X.npy',mmap_mode='r'),mean,sd)
    cv=torch.from_numpy(np.load(OFFICIAL/'val-cat.npy').astype('i8'))
    out={'device':str(device),'seed':SEED,'fit':len(fit),'hold':len(hold),'epochs':EPOCHS,'schedules':{}}
    for arm in ARMS:
        q=None if arm=='hard' else torch.from_numpy(np.load(WORK/('target-'+arm+'.npy')))
        out['schedules'][arm]=one(arm,x,c,hard,q,off,fit,hold,xh,ch,xv,cv,device)
        save('training',out)
    assert len({s['steps'] for s in out['schedules'].values()})==1

if __name__=='__main__':main()
