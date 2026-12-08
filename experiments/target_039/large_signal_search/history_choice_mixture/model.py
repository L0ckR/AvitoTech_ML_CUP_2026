"""Candidate choice distributions conditional on individual historical events."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HISTORY = 32


def batch(shard, ids, bank):
    raw = shard.batch(ids)
    width = min(HISTORY, raw["hidx"].shape[1])
    def lookup(index):
        ok=index>=0
        a=np.zeros((*index.shape,128),dtype="i1")
        a[ok]=bank[index[ok]]
        return torch.from_numpy(a)
    output={k:torch.from_numpy(raw[k]) for k in ("x","rank","pad","user","target","pos","size")}
    output["cat"]=torch.from_numpy(raw["cat"].astype("i8"))
    output["item"]=lookup(raw["idx"])
    output["history"]=lookup(raw["hidx"][:,:width])
    output["hpad"]=torch.from_numpy(raw["hpad"][:,:width])
    for k in ("hcat","htype","hsource"):
        output[k]=torch.from_numpy(raw[k][:,:width].astype("i8"))
    return output


class Choice(nn.Module):
    def __init__(self, separate):
        super().__init__()
        self.separate=separate
        self.category=nn.Embedding(64,12,padding_idx=0)
        self.kind=nn.Embedding(32,5,padding_idx=0)
        self.channel=nn.Embedding(32,5,padding_idx=0)
        self.item=nn.Linear(128,32,bias=False)
        self.query=nn.Linear(128,32,bias=False)
        self.base=nn.Sequential(nn.Linear(10+12+32+32+6,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,1))
        self.gate=nn.Sequential(nn.Linear(12+5+5+4,24),nn.SiLU(),nn.Linear(24,1))
        self.user_gate=nn.Parameter(torch.tensor(0.))
        self.gain=nn.Parameter(torch.tensor([2.,.1,1.]))
        self.bias=nn.Embedding(9,1)
        nn.init.zeros_(self.bias.weight)

    def forward(self,b,production=False):
        it=F.normalize(b["item"].float(),dim=-1)
        u=F.normalize(b["user"].float(),dim=-1)
        h=F.normalize(b["history"].float(),dim=-1)
        cat=self.category(b["cat"])
        i_repr=torch.tanh(self.item(it*math.sqrt(128)))
        u_repr=torch.tanh(self.query(u*math.sqrt(128)))
        h_repr=torch.tanh(self.query(h*math.sqrt(128)))
        hu=(h*u[:,None]).sum(-1)
        iu=(it*u[:,None]).sum(-1)
        affinity=torch.bmm(h,it.transpose(1,2))
        valid=~b["hpad"]
        hcount=valid.sum(1,keepdim=True).clamp_min(1)
        same=(b["hcat"][:,:,None]==b["cat"][:,None,:]) & valid[:,:,None] & (b["hcat"][:,:,None]>0)
        avg=(affinity*valid[:,:,None]).sum(1)/hcount
        max_value=torch.cat((torch.zeros_like(iu[:,None,:]),affinity.masked_fill(~valid[:,:,None],-2)),1).amax(1)
        scalars=torch.stack((iu,avg,max_value,same.sum(1)/hcount,
                             (~b["item"].ne(0).any(-1)).float(),
                             (b["size"].float().log1p()/6)[:,None].expand_as(iu)),-1)
        base=self.base(torch.cat((b["x"].float(),b["rank"].float(),cat,i_repr,i_repr*u_repr[:,None],scalars),-1)).squeeze(-1)
        age=torch.arange(h.shape[1],device=h.device).float()[None,:].expand_as(hu)
        gate_inputs=torch.cat((self.category(b["hcat"]),self.kind(b["htype"]),self.channel(b["hsource"]),
                               torch.stack((hu,age.log1p()/4,(age==0).float(),(~b["history"].ne(0).any(-1)).float()),-1)),-1)
        gate=self.gate(gate_inputs).squeeze(-1).masked_fill(~valid,-1e4)
        gate=torch.cat((self.user_gate.expand(len(u),1),gate),1).log_softmax(1)
        hs=torch.bmm(h_repr,i_repr.transpose(1,2))/math.sqrt(i_repr.shape[-1])
        us=(i_repr*u_repr[:,None,:]).sum(-1)/math.sqrt(i_repr.shape[-1])
        hist=self.gain[0]*affinity+self.gain[1]*hs+self.gain[2]*same
        user=self.gain[0]*iu+self.gain[1]*us
        utilities=base[:,None,:]+torch.cat((user[:,None,:],hist),1)
        utilities=utilities.masked_fill(b["pad"][:,None,:],-1e4)
        if self.separate:
            score=torch.logsumexp(gate[:,:,None]+utilities.log_softmax(-1),dim=1)
        else:
            score=(gate.exp()[:,:,None]*utilities).sum(1)
        if production:
            edges=b["pos"].new_tensor([0,1,2,4,9,19,39,79])
            score=score+self.bias(torch.bucketize(b["pos"].long().contiguous(),edges.long())).squeeze(-1)
        return score.masked_fill(b["pad"],-1e4)
