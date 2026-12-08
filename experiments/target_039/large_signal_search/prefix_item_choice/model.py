import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data import WORK, WIDTH

CONTEXT = 24
DIM = 64


def tensor_file(path):
    return torch.from_numpy(np.load(path)).cuda()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3*DIM)
        self.output = nn.Linear(DIM, DIM)
        self.mlp = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 2*DIM), nn.GELU(), nn.Linear(2*DIM, DIM))

    def forward(self, x, valid):
        b,n,_ = x.shape
        q,k,v = self.qkv(self.norm(x)).reshape(b,n,3,4,DIM//4).permute(2,0,3,1,4).unbind()
        result=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:])
        x=x+self.output(result.transpose(1,2).reshape(b,n,DIM))
        return x+self.mlp(x)


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.item_raw=nn.Linear(128,DIM)
        self.code=nn.Embedding(4097,DIM,padding_idx=0)
        self.item_head=nn.Sequential(nn.LayerNorm(DIM),nn.Linear(DIM,DIM),nn.GELU(),nn.Linear(DIM,DIM))
        self.category=nn.Embedding(70,DIM,padding_idx=0)
        self.kind=nn.Embedding(16,DIM,padding_idx=0)
        self.source=nn.Embedding(36,DIM,padding_idx=0)
        self.place=nn.Embedding(CONTEXT,DIM)
        self.summary=nn.Parameter(torch.zeros(1,1,DIM))
        self.blocks=nn.ModuleList([Block(),Block()])
        self.query=nn.Sequential(nn.LayerNorm(DIM),nn.Linear(DIM,DIM))
        self.temperature=nn.Parameter(torch.tensor(math.log(8.0)))

    def token(self, ix, bank):
        vec=F.normalize(bank[0][ix].float(),dim=-1)*math.sqrt(128)
        return self.item_raw(vec)+self.code(bank[1][ix].long())*.35

    def target(self, ix, bank):
        return F.normalize(self.item_head(self.token(ix,bank)).float(),dim=-1)

    def state(self, owner, cut, history, bank, shuffled):
        step=torch.arange(CONTEXT,device=owner.device)
        slots=cut[:,None]+1+step
        safe=slots.clamp(0,WIDTH-1).long()
        seq=history["history"][owner[:,None],safe].long()
        valid=(slots<WIDTH)&(seq!=0)
        x=self.token(seq,bank)
        for name,layer in (("cat",self.category),("type",self.kind),("source",self.source)):
            x=x+.3*layer((history[name][owner[:,None],safe].long()+1).clamp_min(0))
        position=step
        if shuffled:
            # Within the available prefix, reassign distinct position embeddings uniformly.
            # Padding has no position in this permutation and no path to the query token.
            key=history["random"][owner[:,None],safe]
            position=key.masked_fill(~valid, 2.).argsort(1).argsort(1)
        x=x+.35*self.place(position)
        x=torch.cat((self.summary.expand(len(owner),1,DIM),x),dim=1)
        mask=F.pad(valid,(1,0),value=True)
        for block in self.blocks:
            x=block(x,mask)
        return F.normalize(self.query(x[:,0]).float(),dim=-1)

    def similarity(self, query, targets):
        return (query*targets).sum(-1)*self.temperature.clamp(max=math.log(40)).exp()


def bank_data(split):
    return tuple(tensor_file(WORK/f"{split}-{name}.npy") for name in ("vectors","codes"))


def history_data(part):
    history={name:tensor_file(WORK/f"{part}-{name}.npy") for name in ("history","cat","type","source")}
    # Row ordering is determined only by the immutable roster of this split.
    rng=np.random.default_rng({"organic":93727,"source":93739,"val":93761,"test":93809}[part])
    priorities=rng.random(history["history"].shape,dtype=np.float32)
    history["random"]=torch.from_numpy(priorities).cuda()
    return history
