"""Target-aware sequential ranker with a strictly historical next-listing objective."""
import hashlib
import math
import os
import runpy
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 64
HEADS = 2
ATTENTION_SCALE = 1 / 128
REFERENCE_SHA = 'd3c870920f3ac2c39ccc59ae28ccf1e70958a229eb4b5f075f6f3efb18afb936'


@lru_cache(maxsize=1)
def upstream_output():
    path = Path(os.environ.get('AVITO_HSTU_LINEAR', '/tmp/avito-reference-pt-hstu-linear.py'))
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError('Unexpected reference HSTU revision')
    return runpy.run_path(str(path))['pytorch_hstu_compute_output']


def isolated_attention(q, k, v, history_valid, mode):
    """Causal history, followed by independent targets attending history and themselves."""
    h = history_valid.shape[1]
    length = q.shape[2]
    time = torch.arange(length, device=q.device)
    history_mask = history_valid[:, None, :] & (time[:h] <= time[:, None])
    logits = (q @ k[:, :, :h].transpose(2, 3)) * (q.shape[-1] ** -.5)
    diagonal = (q * k).sum(dim=-1, keepdim=True) * (q.shape[-1] ** -.5)
    if mode == 'softmax':
        # The separate diagonal is solely for candidates. History already includes its own key.
        logits = logits.masked_fill(~history_mask[:, None], -1e4)
        diagonal = diagonal.masked_fill(time[None, None, :, None] < h, -1e4)
        weights = torch.cat((logits, diagonal), dim=-1).softmax(dim=-1)
        history_weight = weights[:, :, :, :h] * history_mask[:, None]
        self_weight = weights[:, :, :, h:] * (time[None, None, :, None] >= h)
    else:
        history_weight = F.silu(logits) * history_mask[:, None] * ATTENTION_SCALE
        self_weight = F.silu(diagonal) * (time[None, None, :, None] >= h) * ATTENTION_SCALE
    return history_weight @ v[:, :, :h] + self_weight * v


class TransductionBlock(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.project = nn.Linear(WIDTH, 4 * WIDTH)
        self.output_norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.out = nn.Parameter(torch.empty(3 * WIDTH, WIDTH))
        nn.init.xavier_uniform_(self.out)
        nn.init.xavier_uniform_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, sequence, history_valid):
        b, length, width = sequence.shape
        u, v, q, k = F.silu(self.project(self.norm(sequence))).chunk(4, dim=-1)
        def heads(x):
            return x.reshape(b, length, HEADS, width // HEADS).transpose(1, 2)
        att = isolated_attention(heads(q), heads(k), heads(v), history_valid, self.mode)
        ctx = att.transpose(1, 2).reshape(-1, width)
        result = upstream_output()(ctx, u.reshape(-1, width), sequence.reshape(-1, width),
                                   self.output_norm.weight, self.output_norm.bias, self.out,
                                   eps=1e-6, dropout_ratio=.05, training=self.training,
                                   concat_u=True, concat_x=True)
        return result.view(b, length, width)


def normalized(vec):
    magnitude = torch.linalg.vector_norm(vec.float(), dim=-1, keepdim=True)
    return (vec.float() / magnitude.clamp_min(1.)).to(torch.bfloat16), magnitude.log1p() / 8


@torch.no_grad()
def inputs(batch, bank):
    def lookup(idx):
        raw = bank[idx.clamp_min(0).long()]
        return raw.masked_fill((idx < 0).unsqueeze(-1), 0)
    candidate, cmag = normalized(lookup(batch['idx']))
    history, hmag = normalized(lookup(batch['hidx']))
    user, umag = normalized(batch['user'])
    valid = ~batch['pad']; hvalid = ~batch['hpad']
    x = batch['x'].float(); ranks = batch['rank']
    bn, nc = valid.shape
    nc_valid = valid.sum(1, keepdim=True).clamp_min(1)
    xc = x - (x * valid[:, :, None]).sum(1, keepdim=True) / nc_valid[:, :, None]
    cat = batch['cat'].long().clamp(0, 63)
    hcat = batch['hcat'].long().clamp(0, 63)
    counts = torch.zeros((bn, 64), device=cat.device).scatter_add_(1, cat, valid.float())
    share = counts.gather(1, cat) / nc_valid
    uc = (user[:, None] * candidate).sum(-1).float()
    summaries = []
    if history.shape[1]:
        cs = (candidate @ history.transpose(1, 2)).float()
        observed = hvalid & (batch['hidx'] >= 0)
        for width in (4, 24, 128):
            m = observed[:, None, :width]
            values = cs[:, :, :width]
            maximum = values.masked_fill(~m, -2).amax(-1)
            average = (values*m).sum(-1) / m.sum(-1).clamp_min(1)
            summaries.extend((torch.where(m.any(-1), maximum, 0), average))
    else:
        summaries = [torch.zeros_like(uc) for _ in range(6)]
    stats = torch.stack([*summaries, uc, cmag.squeeze(-1), (batch['idx']<0).float(),
                         share, nc_valid.float().log().expand(-1,nc)/6.,
                         umag.expand(-1,nc)], dim=-1)
    numeric = torch.cat((4*(x-.5), 2*(ranks-.5), 4*xc, (x==0).float(), stats), dim=-1)
    return dict(candidate=candidate, user=user, history=history.flip((1,)), numeric=numeric,
                ccat=cat, hcat=hcat.flip((1,)), htype=batch['htype'].long().clamp(0,15).flip((1,)),
                hsource=batch['hsource'].long().clamp(0,40).flip((1,)), valid=hvalid.flip((1,)),
                hidx=batch['hidx'].flip((1,)), pad=batch['pad'])


class Ranker(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mixing = 'softmax' if mode=='softmax' else 'hstu'
        self.item = nn.Linear(128, WIDTH)
        self.person = nn.Linear(128, WIDTH)
        self.category = nn.Embedding(64, WIDTH)
        self.kind = nn.Embedding(16, WIDTH)
        self.source = nn.Embedding(41, WIDTH)
        self.ordinal = nn.Embedding(128, WIDTH)
        self.numeric = nn.Sequential(nn.Linear(32, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.layers = nn.ModuleList([TransductionBlock(self.mixing) for _ in range(2)])
        self.hist_query = nn.Linear(WIDTH, WIDTH)
        self.hist_key = nn.Linear(WIDTH, WIDTH)
        self.score = nn.Sequential(nn.Linear(WIDTH + 3 * 128 + 32, 128), nn.LayerNorm(128),
                                   nn.SiLU(), nn.Dropout(.08), nn.Linear(128, 48), nn.SiLU(), nn.Linear(48,1))
        self.position = nn.Embedding(1200, 1)
        self.edge = nn.Embedding(2, 1)
        nn.init.zeros_(self.position.weight); nn.init.zeros_(self.edge.weight)

    def forward(self, d, auxiliary=False):
        item = self.item(d['candidate'] * math.sqrt(128)) + self.category(d['ccat']) * .3
        hist = self.item(d['history'] * math.sqrt(128)) + self.category(d['hcat'])*.3
        event = hist + .3*(self.kind(d['htype']) + self.source(d['hsource']))
        position = (d['valid'].long().cumsum(1)-1).clamp(0,127)
        event = event + .3*self.ordinal(position)
        person = self.person(d['user'] * math.sqrt(128))
        history_valid = F.pad(d['valid'],(0,1),value=True)
        tokens = torch.cat((event,person[:,None],item+self.numeric(d['numeric'])),dim=1).to(torch.bfloat16)
        for block in self.layers:
            tokens=block(tokens, history_valid)
        features = torch.cat((tokens[:,history_valid.shape[1]:], d['candidate']*math.sqrt(128),
                              (d['user'][:,None]*math.sqrt(128)).expand_as(d['candidate']),
                              d['candidate']*d['user'][:,None]*128, d['numeric']),dim=-1)
        logits = self.score(features).squeeze(-1).float()
        if not auxiliary or hist.shape[1]<2:
            return logits, None
        past = F.normalize(self.hist_query(tokens[:,:hist.shape[1]-1]).float(), dim=-1)
        future = F.normalize(self.hist_key(hist[:,1:]).float(), dim=-1)
        return logits,(past,future)

    def production_bias(self, batch):
        p = batch['pos'].long(); last = p.masked_fill(batch['pad'],-1).amax(1,keepdim=True)
        unusual = p == torch.where(last>=30,last,last-2)
        return self.position(batch['pos_cell'].long()).squeeze(-1) + self.edge(unusual.long()).squeeze(-1)


def auxiliary_loss(predictions,d):
    if predictions is None:
        return d['numeric'].new_zeros(())
    q, target = predictions
    idx = d['hidx']; valid=(idx[:,:-1]>=0)&(idx[:,1:]>=0)&(idx[:,:-1]!=idx[:,1:])
    positive=(q*target).sum(-1)*8
    other=target.roll(1,0); other_id=idx[:,1:].roll(1,0)
    cross=valid&(other_id>=0)&(other_id!=idx[:,1:])&(other_id!=idx[:,:-1])
    if 'uid' in d:
        buyer=d['uid']
        cross &= ((buyer>0)&(buyer.roll(1)>0)&(buyer!=buyer.roll(1)))[:,None]
    loss=F.softplus((q*other).sum(-1)*8-positive)
    first=(loss*cross).sum()/cross.sum().clamp_min(1)
    if q.shape[1]<=4:
        return first
    later=idx[:,5:]; actual=idx[:,1:-4]
    same=valid[:,:-4]&(later>=0)&(later!=actual)&(later!=idx[:,:-5])
    diff=(q[:,:-4]*target[:,4:]).sum(-1)*8-positive[:,:-4]
    second=(F.softplus(diff)*same).sum()/same.sum().clamp_min(1)
    return (first+second)*.5
