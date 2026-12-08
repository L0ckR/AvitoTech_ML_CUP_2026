"""Estimate history-to-offer affinity via matched pairwise choices, including the reconstructed past."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..dec04_ensemble.mixer import layout
from ..dec04_signal.competition import load
from ..dec04_signal.semantic import bank
from .data import OUT,H,NEG,SEED,older

ARMS=('click','cross_buyer','same_offer')
STEPS=(300,900)

class Affinity(nn.Module):
    def __init__(self):
        super().__init__()
        self.item=nn.Linear(128,64,bias=False)
        self.past=nn.Linear(128,64,bias=False)
        with torch.no_grad():self.past.weight.copy_(self.item.weight)
        self.event=nn.Embedding(16,5)
        nn.init.zeros_(self.event.weight)
        self.identity=nn.Parameter(torch.zeros(5))
        self.recency=nn.Parameter(torch.full((5,),-.35))
        self.head=nn.Sequential(nn.Linear(27,40),nn.LayerNorm(40),nn.SiLU(),nn.Linear(40,1))
        self.register_buffer('age',torch.log1p(torch.arange(H,dtype=torch.float32)))

    def forward(self,c,h,cats,hcats,events,mask):
        c=F.normalize(c.float(),dim=-1);h=F.normalize(h.float(),dim=-1)
        cp=F.normalize(self.item(c).unflatten(-1,(4,16)),dim=-1)
        hp=F.normalize(self.past(h).unflatten(-1,(4,16)),dim=-1)
        dots=torch.einsum('bcfd,bhfd->bchf',cp,hp)
        raw=(c @ h.transpose(1,2)).unsqueeze(-1)
        dots=torch.cat((raw,dots),dim=-1)
        inside=(cats.expand(-1,c.shape[1]).unsqueeze(-1)==hcats.unsqueeze(1))&mask.unsqueeze(1)
        valid=mask[:,None,:,None]
        gate=4*dots+self.event(events)[:,None]+self.recency*self.age[:,None]+inside[...,None]*self.identity
        weights=torch.softmax(gate.masked_fill(~valid,-1e4),dim=2)*valid
        length=mask.sum(-1).clamp_min(1)[:,None,None]
        avg=(dots*valid).sum(2)/length
        best=dots.masked_fill(~valid,-1).amax(2)
        within=dots.masked_fill(~inside[...,None],-1).amax(2)
        short=(dots[:,:,:4]*valid[:,:,:4]).sum(2)/mask[:,:4].sum(-1).clamp_min(1)[:,None,None]
        count=inside.sum(-1,keepdim=True).float()
        x=torch.cat((avg,best,within,short,(weights*dots).sum(2),torch.log1p(count),count/length),-1)
        return self.head(x).squeeze(-1)

def train():
    torch.set_num_threads(2)
    with np.load(OUT/'metadata.npz') as ds:d=dict(ds)
    hv=np.load(OUT/'history.npy',mmap_mode='r')
    cv=np.load(OUT/'choice.npy',mmap_mode='r')
    pseudo=np.flatnonzero(d['mode']==0);real=np.flatnonzero(d['mode']==1)
    bycat={k:pseudo[d['category'][pseudo]==k] for k in np.unique(d['category'])}
    # A control shares the positive, buyer history and category with the same-offer arm.
    # Its decoys are historical positives of different buyers in that category.
    pseudo=pseudo[np.array([len(bycat[c])>=12 for c in d['category'][pseudo]])]
    rq=np.random.default_rng(SEED+1)
    controls=np.zeros((len(cv),NEG),dtype='i4')
    for cat in np.unique(d['category'][pseudo]):
        rows=pseudo[d['category'][pseudo]==cat];pool=bycat[cat]
        drawn=rq.choice(pool,(len(rows),NEG))
        for _ in range(24):
            bad=d['feed'][rows,None]==d['feed'][drawn]
            for j in range(NEG):
                bad[:,j]|=(cv[rows,0]==cv[drawn[:,j],0]).all(1)
                if j:bad[:,j]|=(drawn[:,j,None]==drawn[:,:j]).any(1)
            if not bad.any():break
            drawn[bad]=rq.choice(pool,bad.sum())
        if bad.any():rows=rows[~bad.any(1)];drawn=drawn[~bad.any(1)]
        controls[rows]=drawn
    pseudo=pseudo[controls[pseudo].any(1)]
    for arm in ARMS:
        if (OUT/f'{arm}-{STEPS[-1]}.pt').is_file():continue
        rng=np.random.default_rng(SEED+2);torch.manual_seed(SEED)
        model=Affinity();opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.015)
        for i in range(1,max(STEPS)+1):
            # Identical batches in the two mixed arms, including the supervised half.
            observed=rng.choice(real,96);history=rng.choice(pseudo,96)
            if arm=='click':history=rng.choice(real,96)
            r=np.r_[observed,history]
            candidates=cv[r].copy()
            if arm=='cross_buyer':candidates[len(observed):,1:]=cv[controls[history],0]
            y=model(torch.from_numpy(candidates),torch.from_numpy(hv[r]),
                    torch.from_numpy(d['category'][r].astype('i8'))[:,None],
                    torch.from_numpy(d['cat'][r].astype('i8')),torch.from_numpy(d['event'][r].astype('i8')),
                    torch.from_numpy(d['mask'][r]))
            loss=F.cross_entropy(y,torch.zeros(len(r),dtype=torch.long))
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if i in STEPS:
                tmp=OUT/f'{arm}.tmp'
                torch.save(model.state_dict(),tmp);tmp.replace(OUT/f'{arm}-{i}.pt')
            if i%150==0:print(arm,i,float(loss.detach()),flush=True)
    (OUT/'fit.json').write_text(json.dumps(dict(arms=ARMS,steps=STEPS,pseudo_pool=len(pseudo),observed_pool=len(real),seed=SEED))+'\n')


@torch.inference_mode()
def score(split):
    f,off,n,g=layout(split)
    ho=f['hist_off'].to_numpy();nh=f['H'].to_numpy()
    hi,hidx,hcat,het=[load(split,k) for k in ('hist_item_id','hist_emb_idx','hist_category_id','hist_event_type')]
    cidx,cc=load(split,'cand_emb_idx'),load(split,'cand_category_id')
    emb=bank(split)
    nets=[]
    for arm in ARMS:
        for i in STEPS:
            net=Affinity().eval()
            net.load_state_dict(torch.load(OUT/f'{arm}-{i}.pt',map_location='cpu',weights_only=True));nets.append(net)
    dest=np.zeros((len(g),len(nets)),dtype='f4')
    order=np.argsort(n,kind='stable')
    for lo in range(0,len(order),48):
        ids=order[lo:lo+48]
        past=[older(ho[k],nh[k],0,hi,hidx,hcat,het) for k in ids]
        hx,_,hc,he,_=zip(*past)
        hx=np.stack(hx);hm=hx>=0;hist=emb[np.maximum(0,hx)];hist[~hm]=0
        slots=np.arange(n[ids].max())
        mask=slots[None,:]<n[ids,None]
        rows=off[ids,None]+np.where(mask,slots,0)
        ci=cidx[rows];cand=emb[np.maximum(0,ci)];cand[ci<0]=0
        inp=[torch.from_numpy(z) for z in (cand,hist,cc[rows].astype('i8'),np.stack(hc).astype('i8'),np.stack(he).astype('i8'),hm)]
        for j,net in enumerate(nets):dest[rows[mask],j]=net(*inp).numpy()[mask]
    if not np.isfinite(dest).all():raise ValueError('Nonfinite affinity')
    np.save(OUT/f'{split}-features.npy',dest)
    print(split,dest.shape,flush=True)

if __name__=='__main__':
    train()
    for name in ('val','test'):score(name)
