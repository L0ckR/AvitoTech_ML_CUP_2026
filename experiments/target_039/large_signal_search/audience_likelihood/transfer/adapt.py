"""Fine-tune the same conditional scorer on observed display selections vs skips."""
from pathlib import Path
import math
import numpy as np
import torch
from torch.nn import functional as F

from .model import WORK,BASE,SEED,Model,tensor,onefile,vectors,setup,save,predict

SOURCE=Path('/tmp/avito-display-response')
SPECS={'adapt_from_real':('real',False),'adapt_from_owner_sham':('owner_sham',False),
       'adapt_from_init':(None,False),'adapt_sham_targets':('real',True)}
BATCH=512


def data(tag,device):
    with np.load(SOURCE/(f'transfer-{tag}.npz')) as z:
        sign=z['sign'].astype('f4');pos=z['selected_doc'];neg=z['pass_docs'];r=z['iidx'];k=z['refidx']
        assert (r!=k).all()
        ids=np.unique(np.r_[r,k]);ii=np.searchsorted(ids,r);kk=np.searchsorted(ids,k)
        store=onefile(BASE,'donor-state');good=(neg>=0)&(store[neg.clip(0)]!=0).any(2)
        keep=(store[pos]!=0).any(1)&good.any(1)
        kept=np.flatnonzero(keep)
        assert len(kept)>0 and set(np.unique(sign))=={-1.,1.}
        # Padded or not observed skip buyers have zero case weight.
        return dict(d=tensor(store[pos[kept]],device),e=tensor(store[neg[kept].clip(0)],device),
              ok=tensor(good[kept],device),sign=tensor(sign[kept],device),j=tensor(ii[kept],device),k=tensor(kk[kept],device),
              v=tensor(np.column_stack((vectors('train')[ids],onefile(BASE,'train-item')[ids])),device),
              before=len(r),n=len(kept),pairs=int(good[kept].sum()))


def margins(net,x,ix):
    n=len(ix);k=x['e'].shape[1]
    dv=net.listing(torch.cat([x['v'][x['j'][ix]],x['v'][x['k'][ix]]]))
    v=dv[:n]-dv[n:]
    pre=net.buyer(torch.cat([x['d'][ix],x['e'][ix].reshape(-1,32)]))
    return 8*((pre[:n,None,:]-pre[n:].reshape(n,k,-1))*v[:,None,:]).sum(2)


@torch.inference_mode()
def hold_result(net,x):
    diff=margins(net,x,tensor(np.arange(x['n']),x['d'].device));mask=x['ok']
    return dict(n=x['n'],n_skips=x['pairs'],case_balanced_pair_accuracy=float((((diff>0)+.5*(diff==0))*mask).sum(1).div(mask.sum(1)).mean()),
                case_balanced_loss=float((F.softplus(-diff)*mask).sum(1).div(mask.sum(1)).mean()),
                aggregate_case_accuracy=float((((diff*mask).sum(1)>0)+.5*((diff*mask).sum(1)==0)).mean()))


@torch.inference_mode()
def center(net,x):
    z=torch.zeros(48,device=x['d'].device)
    for from_ in range(0,x['n'],BATCH):
        s=slice(from_,from_+BATCH);d=x['d'][s];e=x['e'][s];mask=x['ok'][s]
        h=net.buyer(d);he=net.buyer(e.reshape(-1,32)).reshape(len(d),e.shape[1],-1)
        z+=(h+(he*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]).sum(0)
    return z/(2*x['n'])


def main():
    dev=setup();fit=data('train',dev);held=data('hold',dev);output={}
    for arm,(init,sham) in SPECS.items():
        torch.manual_seed(SEED)
        net=Model().to(dev)
        if init:
            ck=torch.load(WORK/(init+'.pt'),map_location=dev,weights_only=True);net.load_state_dict(ck['model'])
        before=hold_result(net,held);tr=[]
        opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.005)
        for ep in range(2):
            ix=np.random.default_rng(SEED+ep).permutation(fit['n']);losses=[]
            for i in range(0,len(ix),BATCH):
                b=tensor(ix[i:i+BATCH],dev);m=margins(net,fit,b);mask=fit['ok'][b]
                if sham:m=m*fit['sign'][b,None]
                loss=((F.softplus(-m)*mask).sum(1)/mask.sum(1)).mean()
                f=(ep+i/len(ix))/2;opt.param_groups[0]['lr']=.00005+.00015*.5*(1+math.cos(math.pi*f))
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(loss.detach())
            tr.append(dict(epoch=ep+1,steps=len(losses),mean_batch_loss=torch.stack(losses).mean().item()))
        net.eval();mean=center(net,fit)
        torch.save(dict(model=net.state_dict(),mean=mean.cpu(),seed=SEED),WORK/(arm+'.pt'))
        output[arm]=dict(train=tr,before=before,after=hold_result(net,held))
        print(arm,output[arm]['after'],flush=True)
    save('adapt-training.json',dict(train_cases=fit['n'],train_source_cases=fit['before'],train_skip_pairs=fit['pairs'],
        held_cases=held['n'],held_source_cases=held['before'],held_skip_pairs=held['pairs'],batch=BATCH,models=output))
    predict(tuple(SPECS))


if __name__=='__main__':main()
