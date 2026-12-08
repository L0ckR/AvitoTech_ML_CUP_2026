"""A shared item decoder with explicit leave-one-out candidate-set attention sums."""

import sys

sys.path.append("/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages")
import torch
from torch import nn
from torch.nn import functional as F

D, K = 48, 6


class SetRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.category = nn.Embedding(80, 16)
        self.item = nn.Sequential(
            nn.Linear(144, 96), nn.SiLU(), nn.Linear(96, D), nn.LayerNorm(D)
        )
        self.user = nn.Sequential(nn.Linear(128, D), nn.LayerNorm(D))
        self.act = nn.Embedding(132, D)
        self.age = nn.Embedding(25, D)
        self.slate_gate = nn.Linear(D, K)
        self.hist_gate = nn.Linear(D, K)
        self.query = nn.Linear(D, D, bias=False)
        self.decode = nn.Sequential(
            nn.Linear(D * 7, 128),
            nn.SiLU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.membership = nn.Linear(64, 1)
        self.action = nn.Linear(64, 1)
        self.pos = nn.Embedding(258, 1)
        self.end = nn.Embedding(258, 1)
        nn.init.zeros_(self.pos.weight)
        nn.init.zeros_(self.end.weight)

    def tokens(self, v, cat):
        z = F.normalize(v.float(), dim=-1) * 8
        return self.item(
            torch.cat([z, self.category((cat.long() + 2).clamp(0, 79))], -1)
        )

    def pooling(self, z, cat, gate):
        weights = gate(z).float().clamp(-6, 6).exp() * (cat >= -1).unsqueeze(-1)
        # A zero null prototype provides a defined empty-set representation.
        return torch.einsum("bnk,bnd->bkd", weights, z), 1 + weights.sum(1), weights

    def structures(self, v, c, h, hc, act, user):
        x = self.tokens(v, c)
        hist = self.tokens(h, hc)
        age = torch.arange(h.shape[1], device=h.device)
        hist = (
            hist
            + self.act((act.long() + 1).clamp(0, 131)) * 0.12
            + self.age(age)[None, :, :] * 0.12
        )
        slate = self.pooling(x, c, self.slate_gate)
        hs, hd, _ = self.pooling(hist, hc, self.hist_gate)
        buyer = self.user(F.normalize(user.float(), dim=-1) * 8)
        return x, slate, hs / hd.unsqueeze(-1), buyer

    def score(self, q, slate, hslots, u, action, leave_out=False):
        total, mass, w = slate
        if leave_out:
            values = (total[:, None, :, :] - q[:, :, None, :] * w[:, :, :, None]) / (
                mass[:, None, :, None] - w[:, :, :, None]
            ).clamp_min(0.99)
        else:
            values = (total / mass[:, :, None])[:, None, :, :]
        cq = self.query(q)
        # Candidate-to-slot attention remains permutation equivariant.
        a = (cq[:, :, None, :] * values).sum(-1) / (D**0.5)
        s = (a.softmax(-1)[:, :, :, None] * values).sum(2)
        b = torch.einsum("bnd,bkd->bnk", cq, hslots) / (D**0.5)
        h = torch.bmm(b.softmax(-1), hslots)
        u = u[:, None, :].expand_as(q)
        features = torch.cat([q, s, h, q * s, q * h, s * h, q * u], -1)
        d = self.decode(features)
        return (self.action(d) if action else self.membership(d)).squeeze(-1)

    def nuisance(self, pos, length):
        return (
            self.pos((pos.long() + 1).clamp(0, 257))
            + self.end((length.long()[:, None] - pos.long()).clamp(0, 257))
        ).squeeze(-1)
