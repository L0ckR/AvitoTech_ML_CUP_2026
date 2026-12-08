"""Compare a shared latent intent for all clicks against a per-click mixture using identical features."""
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
import torch
from torch import nn
from ..fdx_pilot import blend, verify
from ..dec04_exposure.fit import offsets as exposure_offset
from .intent_features import PARENT,OUT,K
from . import scores

torch.set_num_threads(3)


class Slates:
    def __init__(self, split, norm=None):
        d=PARENT/split; modes=OUT/split
        roster=dict(np.load(d/'roster.npz')); self.starts=roster['starts'];self.sizes=np.diff(self.starts)
        self.x=np.load(d/'x.npy').astype('f')
        if not np.isfinite(self.x).all():raise ValueError('Nonfinite input matrix')
        if norm is None:
            rows=np.random.default_rng(433).choice(len(self.x),min(140000,len(self.x)),replace=False)
            mean=self.x[rows].mean(0,dtype='d').astype('f');sd=self.x[rows].std(0,dtype='d').astype('f')
            norm=(mean,np.maximum(sd,.02))
        self.norm=norm
        for i in range(0,len(self.x),65536):
            sl=slice(i,i+65536);self.x[sl]=np.clip((self.x[sl]-norm[0])/norm[1],-6,6)
        self.ed=np.load(modes/'edge.npy')
        info=np.load(modes/'mode.npz')
        self.gt=info['gates'].astype('f');self.ac=info['active']
        self.labels=roster['labels'].astype('f');self.offset=np.zeros(len(self.x),'f')
        if split=='train':
            self.offset=exposure_offset(self.sizes,roster['p'],roster['positions'],self.labels)[0].astype('f')
        assert len(self.starts)-1==len(self.gt) and len(self.ed)==len(self.x)
        self.n=len(self.gt)

    def plan(self, use,rng=None):
        # Nearby slate lengths limit padding while shuffling whole slates.
        out=[]
        for sz in np.unique((self.sizes[use]-1)//20):
            part=use[(self.sizes[use]-1)//20==sz]
            if rng is not None:part=rng.permutation(part)
            capacity=min(192,max(16,8192//((sz+1)*20)))
            out.extend(part[i:i+capacity] for i in range(0,len(part),capacity))
        if rng is not None:rng.shuffle(out)
        return out

    def batch(self, ids):
        slot=np.arange(self.sizes[ids].max())[None,:]
        mask=slot<self.sizes[ids,None]
        index=self.starts[ids,None]+np.where(mask,slot,0)
        return (torch.from_numpy(self.x[index]),torch.from_numpy(self.ed[index].astype('f')),
                torch.from_numpy(self.gt[ids]),torch.from_numpy(self.ac[ids]),torch.from_numpy(mask),
                torch.from_numpy(self.offset[index]),torch.from_numpy(self.labels[index]),index)


class Intent(nn.Module):
    def __init__(self,width,edge_dim,gate_dim):
        super().__init__()
        self.base=nn.Sequential(nn.Linear(width,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,24),nn.SiLU())
        self.base_out=nn.Linear(24,1)
        self.expert=nn.Sequential(nn.Linear(edge_dim+gate_dim+24,32),nn.SiLU(),nn.Linear(32,1))
        self.gate=nn.Sequential(nn.Linear(gate_dim,12),nn.SiLU(),nn.Linear(12,1))
        self.ssim=nn.Parameter(torch.tensor(1.7))
        self.nullmass=nn.Parameter(torch.tensor(.0))

    def forward(self,x,edge,gate,active,mask,offset):
        h=self.base(x)
        ctx=gate.unsqueeze(1).expand(-1,x.shape[1],-1,-1)
        hx=h.unsqueeze(2).expand(-1,-1,K,-1)
        state=self.expert(torch.cat((hx,edge,ctx),dim=-1)).squeeze(-1)
        state=state+self.ssim*(edge[:,:,:,0]+.5*edge[:,:,:,1])
        common=self.base_out(h)+offset.unsqueeze(-1)
        cond=torch.cat((common,common+state),dim=2).masked_fill(~mask.unsqueeze(-1),-1e4)
        lcond=cond.log_softmax(1)
        logits=self.gate(gate).squeeze(-1)+torch.log(gate[:,:,0]+.1)
        lw=torch.cat((self.nullmass.expand(len(x),1),logits.masked_fill(~active,-1e4)),dim=1).log_softmax(1)
        marginal=torch.logsumexp(lcond+lw.unsqueeze(1),dim=2)
        return marginal,lcond,lw


def epoch(model, data, use, rng, opt, objective):
    model.train()
    losses=[];total=0
    for ids in data.plan(use,rng):
        x,edge,gate,active,mask,o,y,_=data.batch(ids)
        m,c,w=model(x,edge,gate,active,mask,o)
        yy=y*mask; n=yy.sum(1)
        if objective=='joint':
            logp=torch.logsumexp((yy.unsqueeze(-1)*c).sum(1)+w,dim=1)
        elif objective=='marginal':
            logp=(yy*m).sum(1)
        else: raise ValueError(objective)
        per=-logp/n.clamp_min(1);loss=per[n>0].mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite intent loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
        losses.append(float(loss.detach())*len(ids));total+=len(ids)
    return sum(losses)/total


@torch.inference_mode()
def predict(model,data):
    model.eval()
    out=np.full(data.starts[-1],np.nan,'f')
    for ids in data.plan(np.arange(data.n)):
        x,edge,gate,active,mask,_,_,index=data.batch(ids)
        # Uniform exposure at scoring time: only time-of-request fields enter.
        m,_,_=model(x,edge,gate,active,mask,torch.zeros_like(mask,dtype=x.dtype))
        out[index[mask.numpy()]]=m.numpy()[mask.numpy()]
    if not np.isfinite(out).all():raise ValueError('Unfilled rows')
    return out


def zscore(pred, table, rowfeed):
    sizes=table['M'].to_numpy(); starts=table['cand_off'].to_numpy()
    centered=pred-(np.add.reduceat(pred.astype('d'),starts)/sizes)[rowfeed]
    sd=np.sqrt(np.add.reduceat(centered**2,starts)/sizes)
    return (centered/np.maximum(sd[rowfeed],1e-8)).astype('f')


def main():
    source=Slates('train');val=Slates('val',source.norm)
    table, rf, keys=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,rf,keys)
    masks=blend.wave_masks(table)
    y=labels['target'].to_numpy()
    anchor=zscore(np.load(scores.OUT/'residual-val.npy'),table,rf)
    e=masks['early']; er=e[rf];ones=np.ones(e.sum(),bool)
    result={}; grid={}; models={}
    for objective in ['marginal','joint']:
        torch.manual_seed(988);rng=np.random.default_rng(988)
        model=Intent(source.x.shape[1],source.ed.shape[-1],source.gt.shape[-1])
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.005)
        for k in range(5):
            if k==3:
                for pg in opt.param_groups:pg['lr']*=.4
            loss=epoch(model,source,np.arange(source.n),rng,opt,objective)
            print(objective,'epoch',k+1,'loss',loss,flush=True)
            if k+1 not in (2,5):continue
            v=predict(model,val); score=zscore(v,table,rf)
            for w in [0,.125,.25,.5,1.0]:
                part=(1-w)*anchor[er]+w*score[er]
                grid[(objective,k+1,w)]=float(scores.pack(part,y[er],table.filter(e),ones).mean())
            # Retain train-only validation scores for auditing either objective.
            np.save(OUT/f'{objective}-{k+1}-val.npy',score,allow_pickle=False)
            torch.save(model.state_dict(),OUT/f'{objective}-{k+1}.pt')
        result[objective]={wave:float(scores.pack(score,y,table,m).mean()) for wave,m in masks.items()}
        models[objective]=model
    selected=max(grid,key=grid.get);obj,ep,w=selected
    raw=np.load(OUT/f'{obj}-{ep}-val.npy')
    final=(1-w)*anchor+w*raw
    waves,sig=scores.official_report(labels,final,table,rf,masks)
    np.save(OUT/'intent-val.npy',final)
    del source.x,source.ed,val.x,val.ed
    tst=Slates('test',source.norm); tm,tr,tk=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
    model=models[obj];model.load_state_dict(torch.load(OUT/f'{obj}-{ep}.pt',map_location='cpu',weights_only=True))
    raw=zscore(predict(model,tst),tm,tr)
    np.save(OUT/'source-test.npy',raw)
    np.save(OUT/'source-val.npy',np.load(OUT/f'{obj}-{ep}-val.npy'))
    final=(1-w)*zscore(np.load(scores.OUT/'residual-test.npy'),tm,tr)+w*raw
    np.save(OUT/'intent-test.npy',final)
    receipt=blend.serialize_submission(OUT/'intent-submission.parquet',final,tk,blend.TEMPLATE)
    meta=dict(train_feeds=source.n,epochs=5,objectives=result,early_grid={str(k):v for k,v in grid.items()},selected=selected,
              waves=waves,scorer=sig,test=receipt)
    (OUT/'intent.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(selected,waves,flush=True)

if __name__=='__main__':main()
