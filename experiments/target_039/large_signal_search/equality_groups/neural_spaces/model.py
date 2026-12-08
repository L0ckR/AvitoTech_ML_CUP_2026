"""Buyer–candidate compatibility in two complementary item subspaces."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Relations(nn.Module):
    def __init__(self,dimensions,width=20):
        super().__init__()
        self.item=nn.Linear(dimensions,width,bias=False)
        self.buyer=nn.Linear(dimensions,width,bias=False)
        self.kind=nn.Embedding(128,1)
        self.source=nn.Embedding(128,1)
        nn.init.zeros_(self.kind.weight); nn.init.zeros_(self.source.weight)

    def forward(self,user,q,history,valid,same,kind,source):
        user=F.normalize(user,dim=-1); q=F.normalize(q,dim=-1); history=F.normalize(history,dim=-1)
        row=valid[:,None,:]
        uq=(q*user[:,None]).sum(-1)
        raw=q@history.transpose(1,2)
        qv=F.normalize(self.item(q),dim=-1)
        hv=F.normalize(self.item(history),dim=-1)
        uv=F.normalize(self.buyer(user),dim=-1)
        learned=qv@hv.transpose(1,2)
        ages=torch.arange(history.shape[1],device=q.device,dtype=q.dtype)
        event=(self.kind(kind).squeeze(-1)+self.source(source).squeeze(-1)).clamp(-4,4)
        attn=torch.softmax((5*raw+3*learned+event[:,None,:]-ages/24).masked_fill(~row,-1000),dim=-1)*row
        avg=attn@hv
        mean_early=(raw[:,:,:4]*row[:,:,:4]).sum(-1)/row[:,:,:4].sum(-1).clamp_min(1)
        def maximum(z,mask):
            return z.masked_fill(~mask,-1).amax(-1)*mask.any(-1)
        stats=torch.stack((uq,(qv*uv[:,None]).sum(-1),maximum(raw,row),maximum(learned,row),maximum(raw,same),
             maximum(learned,same),mean_early,maximum(raw[:,:,:8],row[:,:,:8]),(raw*attn).sum(-1),
             (learned*attn).sum(-1)),dim=-1)
        dense=torch.cat((qv*avg,qv*uv[:,None],torch.abs(qv-avg),stats),dim=-1)
        return dense,raw,learned,attn


class SpaceChoice(nn.Module):
    def __init__(self,axes):
        super().__init__()
        # QR supplies a true orthonormal complement. Keep the original orientation within the first space.
        w=axes.astype(np.float64)
        complete,_=np.linalg.qr(w,mode="complete")
        both=np.column_stack([w,complete[:,w.shape[1]:]])
        np.testing.assert_allclose(both.T@both,np.eye(len(both)),atol=2e-5)
        self.register_buffer("project",torch.tensor(both,dtype=torch.float32))
        self.d=w.shape[1]
        self.first=Relations(self.d)
        self.second=Relations(128-self.d)
        self.head=nn.Sequential(nn.Linear(146,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self,u,q,h,c,hc,kind,source):
        h=h.float(); valid=(hc>=0)&(h.abs().sum(-1)>0)
        same=valid[:,None,:]&(c[:,:,None]==hc[:,None,:])
        # A single projection includes the group and residual coordinates.
        h=h@self.project; u=u.float()@self.project; q=q.float()@self.project
        kind=kind.clamp_min(0); source=source.clamp_min(0)
        x,s1,t1,a1=self.first(u[:,:self.d],q[:,:,:self.d],h[:,:,:self.d],valid,same,kind,source)
        z,s2,t2,a2=self.second(u[:,self.d:],q[:,:,self.d:],h[:,:,self.d:],valid,same,kind,source)
        v=valid[:,None,:]
        union=lambda s:(s.masked_fill(~v,-1).amax(-1)*v.any(-1))
        cross=torch.stack(((a1*s2).sum(-1),(a2*s1).sum(-1),(a1*t2).sum(-1),(a2*t1).sum(-1),
                           union((s1+s2)/2),union(torch.minimum(s1,s2))),dim=-1)
        return self.head(torch.cat((x,z,cross),dim=-1)).squeeze(-1)
