"""Listwise click model with learned content metrics and retrieval from earlier history."""

import torch
from torch import nn
from torch.nn import functional as F
from avito_ranker.model.dense import dense_features
from avito_ranker.model.inputs import InputView

RAW = InputView(())
HEADS = 6
DIM = 32


class ScoreLinear(nn.Linear):
    """Keep the original training precision and resolve close scores in float32 at inference."""

    def forward(self, x):
        if self.training:
            return super().forward(x)
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.float(), self.weight, self.bias)


class ContentRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("dense_mean", torch.zeros(63))
        self.register_buffer("dense_std", torch.ones(63))
        self.proj = nn.Linear(128, HEADS * DIM, bias=False)
        self.event = nn.Embedding(16, HEADS)
        self.source = nn.Embedding(32, HEADS)
        self.recency = nn.Embedding(16, HEADS)
        self.same = nn.Parameter(torch.zeros(HEADS))
        self.cat = nn.Embedding(64, 12)
        self.encoder = nn.Sequential(
            nn.Linear(128 * 2 + 63 + 12 + 5 * HEADS + 2, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 128)
        )
        self.att = nn.MultiheadAttention(128, 4, dropout=0.07, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.10), ScoreLinear(128, 2))
        self.adapter = None
        self.sequence = None
        self.sequence_adapter = None
        nn.init.zeros_(self.event.weight)
        nn.init.zeros_(self.source.weight)
        nn.init.zeros_(self.recency.weight)

    def project(self, v):
        q = self.proj(v).unflatten(-1, (HEADS, DIM))
        return F.normalize(q.float(), dim=-1, eps=1e-5).to(q.dtype)

    def history_parameters(self, b):
        pos = torch.arange(b.history_unit.shape[1], device=b.device)
        lag = (2 * torch.log2(1 + pos.float())).long().clamp_max(15)
        return self.event(b.history_event_type) + self.source(b.history_event_source) + self.recency(lag)

    def forward(self, b, with_aux=False):
        c, h, u = self.project(b.candidate_unit), self.project(b.history_unit), self.project(b.user_unit)
        c_head, h_head = c.transpose(1, 2), h.transpose(1, 2)
        sim = c_head @ h_head.transpose(-1, -2)
        event = self.history_parameters(b)
        same = b.candidate_category[:, :, None] == b.history_category[:, None]
        sim = 8.0 * sim + event.transpose(1, 2)[:, :, None].to(sim.dtype)
        sim = sim + self.same.to(sim.dtype)[None, :, None, None] * same[:, None]
        hkeep = b.history_has_embedding[:, None, None, :]
        masked = sim.masked_fill(~hkeep, -30.0)
        # Exact max, robust soft maximum, support among all events and recent max.
        best = masked.amax(3)
        count = hkeep.sum(3).clamp_min(1).float().log()
        smooth = torch.logsumexp(masked.float(), 3) - count
        support = torch.log1p((sim.sigmoid() * hkeep).sum(3).float())
        recent = masked[..., :24].amax(3)
        user = (c * u[:, None]).sum(-1)
        features = [v.transpose(1, 2).clamp(-8, 8) for v in (best, smooth, support, recent)]
        cos = b.candidate_unit @ b.candidate_unit.transpose(1, 2)
        m = b.candidate_mask
        other = m[:, None, :] & ~torch.eye(m.shape[1], device=b.device, dtype=torch.bool)
        density = ((cos * 9 - 3).sigmoid() * other).sum(-1) / other.sum(-1).clamp_min(1)
        inside = cos.masked_fill(~other, -1.0).amax(-1)
        dense = ((dense_features(b, RAW) - self.dense_mean) / self.dense_std).clamp(-8, 8)
        token = self.encoder(
            torch.cat(
                [
                    12 * b.candidate_unit,
                    90 * b.candidate_unit * b.user_unit[:, None],
                    dense,
                    self.cat(b.candidate_category),
                    *features,
                    user * 8,
                    density[..., None],
                    inside[..., None],
                ],
                -1,
            )
        )
        if self.adapter is not None:
            token = token + self.adapter(b.finetune_extras)
        if self.sequence is not None:
            token = token + self.sequence_adapter(self.sequence.affinities(b))
        q = self.norm(token)
        ctx, _ = self.att(q, q, q, key_padding_mask=~m, need_weights=False)
        scores = self.head(torch.cat([token, ctx], -1)).float()
        if not with_aux:
            return scores[..., 0]
        # At time of the newest event, only the older events are visible to the retrieval loss.
        # Negatives are newest events of other users in this batch.
        usable = b.history_has_embedding[:, 0] & b.history_has_embedding[:, 1:65].any(1)
        prior = event[:, 1:65].float().masked_fill(~b.history_has_embedding[:, 1:65, None], -30)
        pooled = (prior.softmax(1)[..., None] * h[:, 1:65].float()).sum(1)
        pooled = F.normalize(pooled, dim=-1)
        retrieval = torch.einsum("bhd,jhd->bjh", pooled.to(h.dtype), h[:, 0]).float().mean(-1) * 20
        labels = torch.arange(len(usable), device=b.device)
        logits = retrieval.masked_fill(~usable[None, :], -1000)
        loss = (F.cross_entropy(logits, labels, reduction="none") * usable).sum() / usable.sum().clamp_min(1)
        return scores[..., 0], scores[..., 1], loss
