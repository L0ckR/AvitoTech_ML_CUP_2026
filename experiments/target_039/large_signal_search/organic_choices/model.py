"""Learn the match between an organic action and an earlier, independently observed context."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class OrganicMatcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(128,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,96))
        self.kind=nn.Embedding(128,96)
        self.source=nn.Embedding(128,96)
        self.category=nn.Embedding(128,96)
        self.age=nn.Embedding(16,96)
        self.distance=nn.Linear(96,96,bias=False)
        self.value=nn.Linear(96,96)
        self.residual=nn.Sequential(nn.Linear(96*2+7,96),nn.LayerNorm(96),nn.GELU(),
                                    nn.Dropout(.10),nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def history(self,v,cat,etype,src,mask):
        unit=F.normalize(v.float(),dim=-1)
        token=self.project(unit*math.sqrt(128))+.2*(self.kind(etype)+self.source(src)+self.category(cat)+
                           self.age(torch.arange(v.shape[1],device=v.device)))
        key=F.normalize(self.distance(token).unflatten(-1,(4,24)),dim=-1)
        return unit,key,self.value(token).unflatten(-1,(4,24)),mask,cat

    def forward(self,ctx,v,cat):
        h,key,value,mask,hcat=ctx
        q=F.normalize(v.float(),dim=-1)
        item=self.project(q*math.sqrt(128))
        j=F.normalize(item.unflatten(-1,(4,24)),dim=-1)
        sim=q@h.transpose(1,2)
        age=torch.arange(h.shape[1],device=q.device,dtype=q.dtype)
        similarity=torch.einsum("bckd,bhkd->bckh",j,key)*5.+3*sim[:,:,None,:]-.07*age
        weight=F.softmax(similarity.masked_fill(~mask[:,None,None,:],-1e4),-1)*mask[:,None,None,:]
        att=torch.einsum("bckh,bhkd->bckd",weight,value).flatten(2)
        w=mask[:,None,:]*torch.exp2(-age/5.)
        catmask=mask[:,None,:]&(cat[:,:,None]==hcat[:,None,:])
        raw=sim.masked_fill(~mask[:,None,:],-1.)
        best=raw.amax(-1)
        scalar=torch.stack((best,raw[:,:,:4].amax(-1),raw[:,:,0],(sim*w).sum(-1)/w.sum(-1).clamp_min(1),
                            raw.masked_fill(~catmask,-1.).amax(-1),catmask.float().mean(-1),
                            (raw.topk(min(3,raw.shape[-1]),dim=-1).values).mean(-1)),dim=-1)
        return 4*best+self.residual(torch.cat((att*item,torch.abs(att-item),scalar),-1)).squeeze(-1)
