"""A choice model with separate catalogue and buyer-specific utilities."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class ChoiceExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(128, 96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,64))
        self.user = nn.Sequential(nn.Linear(128, 96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,64))
        self.category = nn.Embedding(128,16)
        self.hcat = nn.Embedding(128,64)
        self.etype = nn.Embedding(128,64)
        self.source = nn.Embedding(128,64)
        self.age = nn.Embedding(32,64)
        self.key = nn.Linear(64,64)
        self.query = nn.Linear(64,64)
        self.value = nn.Linear(64,64)
        self.interest = nn.Sequential(nn.Linear(64*4 + 7,128),nn.LayerNorm(128),nn.GELU(),
                                      nn.Dropout(.10),nn.Linear(128,48),nn.GELU(),nn.Linear(48,1))
        self.global_head = nn.Sequential(nn.Linear(64+16+10,96),nn.LayerNorm(96),nn.GELU(),
                                         nn.Dropout(.10),nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
        self.outcome_position = nn.Embedding(24,1)
        self.outcome_end = nn.Embedding(18,1)
        nn.init.zeros_(self.outcome_position.weight)
        nn.init.zeros_(self.outcome_end.weight)

    def buyer(self, user, history, cat, types, sources, valid):
        u = F.normalize(user.float(),dim=-1)
        h = F.normalize(history.float(),dim=-1)
        pos = torch.arange(h.shape[1],device=h.device)
        state = self.item(h*math.sqrt(128)) + .3*(self.hcat(cat)+self.etype(types)+self.source(sources)+self.age(pos))
        keys = self.key(state).reshape(*state.shape[:2],4,16)
        return u,self.user(u*math.sqrt(128)),h,cat,valid,keys,self.value(state).reshape_as(keys)

    def items(self, vec):
        v = F.normalize(vec.float(),dim=-1)
        return v,self.item(v*math.sqrt(128))

    def personal(self, buyer, vec, latent, category):
        u, user, history, hcat, valid, keys, values = buyer
        raw = vec @ history.transpose(1,2)
        q = self.query(latent).reshape(*latent.shape[:2],4,16)
        attended = torch.einsum("bckd,bhkd->bckh",q,keys)*.25 + 2*raw[:,:,None,:]
        hmask = valid[:,None,None,:]
        p = F.softmax(attended.masked_fill(~hmask,-1e4),dim=-1) * hmask
        x = torch.einsum("bckh,bhkd->bckd",p,values).flatten(2)
        mask = valid[:,None,:]
        same = mask & (category[:,:,None]==hcat[:,None,:])
        recency = torch.exp2(-torch.arange(history.shape[1],device=vec.device,dtype=vec.dtype)/6.)
        w = mask * recency
        sim = (vec*u[:,None,:]).sum(-1)
        raw_stats = torch.stack((sim,raw.masked_fill(~mask,-1).amax(-1),raw.masked_fill(~same,-1).amax(-1),
                                 (raw*w).sum(-1)/w.sum(-1).clamp_min(1),same.sum(-1)/mask.sum(-1).clamp_min(1),
                                 (raw[:,:,:4]*mask[:,:,:4]).sum(-1)/mask[:,:,:4].sum(-1).clamp_min(1),
                                 (raw*same).sum(-1)/same.sum(-1).clamp_min(1)),dim=-1)
        user = user[:,None,:].expand_as(latent)
        return self.interest(torch.cat((x*latent,user*latent,torch.abs(x-latent),x,raw_stats),dim=-1)).squeeze(-1)

    def intrinsic(self, latent, category, numeric):
        v = numeric.float().clamp(0,1)
        n = torch.cat(((v-.5)*3,torch.logit(v.clamp(.01,.99))*.5),dim=-1)
        return self.global_head(torch.cat((latent,self.category(category),n),dim=-1)).squeeze(-1)

    def nuisance(self, slot, maxpos):
        edges = slot.new_tensor([0,1,2,3,4,5,7,9,12,15,19,24,29,39,49,63,79,99,127,159,199,255,383])
        pos = torch.bucketize(slot.contiguous(),edges)
        end = (maxpos[:,None]-slot).clamp(0,5) + 6*(maxpos[:,None]>=30).long()+6*(maxpos[:,None]>30).long()
        return self.outcome_position(pos).squeeze(-1)+self.outcome_end(end).squeeze(-1)
