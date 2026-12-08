"""Conditional set-to-vector prediction on the tangent plane of the initial buyer embedding."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def project(x,u):
    return x-(x*u).sum(-1,keepdim=True)*u


class AttentionPool(nn.Module):
    def __init__(self,history):
        super().__init__()
        self.history=history
        self.items=nn.Sequential(nn.Linear(128,48,bias=False),nn.LayerNorm(48),nn.GELU())
        self.cat=nn.Embedding(128,12)
        if history:
            self.kind=nn.Embedding(128,8);self.source=nn.Embedding(128,8);self.age=nn.Embedding(32,8)
        width=48+12+1+(24 if history else 5)
        self.key=nn.Sequential(nn.Linear(width,48),nn.GELU(),nn.Linear(48,32))
        self.value=nn.Linear(width,32)
        self.q=nn.Linear(64,32)
        self.decay=nn.Parameter(torch.tensor([-.2,-.07,-.01,0.]))

    def forward(self,user,u,v,cat,mask,extra):
        x=self.items(v*math.sqrt(128))
        cos=(v*u[:,None,:]).sum(-1)
        pieces=[x,self.cat(cat),cos[:,:,None]]
        if self.history:
            ty,so=extra
            pos=torch.arange(v.shape[1],device=v.device)
            age=((pos.float()+1).log2()*4).long().clamp_max(31)
            pieces.extend([self.kind(ty),self.source(so),self.age(age)[None].expand(len(u),-1,-1)])
        else:pieces.append((extra-.5)*3)
        z=torch.cat(pieces,-1)
        key=self.key(z).reshape(len(u),-1,4,8);query=self.q(user).reshape(len(u),4,8)
        logits=(key*query[:,None]).sum(-1)*.35
        if self.history:logits=logits+self.decay*torch.log1p(pos.float())[:,None]
        w=F.softmax(logits.masked_fill(~mask[:,:,None],-1e4),dim=1)*mask[:,:,None]
        # Separate signed latent summaries and weighted means of the published vectors retain the original geometric basis.
        orig=torch.einsum('bnh,bnd->bhd',w,v)
        latent=torch.einsum('bnh,bnd->bhd',w,self.value(z))
        return orig,latent.flatten(1)


class StateForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.user=nn.Sequential(nn.Linear(128+4,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,64))
        self.history=AttentionPool(True);self.slate=AttentionPool(False)
        self.mix=nn.Sequential(nn.Linear(64+256+8+2,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.08),nn.Linear(160,96),nn.GELU())
        self.free=nn.Linear(96,128,bias=False);self.gates=nn.Linear(96,8)
        nn.init.normal_(self.free.weight,std=.005);nn.init.zeros_(self.gates.weight)
        nn.init.constant_(self.gates.bias,.12)

    def forward(self,u,time,h,hcat,hm,he,hs,c,cat,cm,raw,history_only,common):
        us=self.user(torch.cat((u*math.sqrt(128),time),-1))
        hv,hz=self.history(us,u,h,hcat,hm,(he,hs))
        if history_only:
            cv=torch.zeros_like(hv);cz=torch.zeros_like(hz);cn=torch.zeros_like(hm.sum(1))
        else:
            cv,cz=self.slate(us,u,c,cat,cm,raw);cn=cm.sum(1)
        vv=torch.cat((hv,cv),1)
        scalars=(vv*u[:,None,:]).sum(-1)
        hh=torch.cat((us,hz,cz,scalars,torch.log1p(hm.sum(1).float())[:,None]/5.,
                      torch.log1p(cn.float())[:,None]/5.),-1)
        state=self.mix(hh)
        update=self.free(state)+torch.einsum('bh,bhd->bd',self.gates(state),vv)
        return common+project(update,u)
