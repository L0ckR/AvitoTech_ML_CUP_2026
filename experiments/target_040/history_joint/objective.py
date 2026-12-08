"""Next-item supervision for the same Transformer block used to rank the slate."""
import torch
from torch import nn
from torch.nn import functional as F


class HistoryObjective(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 128)

    @staticmethod
    def causal_tokens(ranker, batch):
        history = batch.history_unit
        length = history.shape[1]
        # The most recent event is at index zero. An older event predicts its successor.
        # No feed-time user embedding, numeric feature, or candidate enters the auxiliary pass.
        position = torch.arange(length, device=history.device)
        prior_count = (batch.history_length[:, None] - 1 - position).clamp_min(0).long()
        token = (ranker.history_content(history) + ranker.event_type(batch.history_event_type)
                 + ranker.event_source(batch.history_event_source) + ranker.category(batch.history_category)
                 + ranker.recency(prior_count) + (~batch.history_has_embedding)[..., None]
                 * ranker.history_missing_vector)
        token = ranker.history_norm(token)
        valid_key = batch.history_mask[:, None, None, :]
        mask = (position[:, None] <= position[None, :])[None, None] & valid_key
        for block in ranker.history_encoder:
            x = block.norm_query(token)
            att = block.attention
            b, n, width = x.shape
            def heads(layer):
                return layer(x).reshape(b, n, att.n_heads, width // att.n_heads).transpose(1, 2)
            # Dropout is disabled only on this auxiliary pass so the paired click task sees the same RNG.
            y = F.scaled_dot_product_attention(heads(att.query), heads(att.key), heads(att.value), attn_mask=mask)
            y = (y * torch.sigmoid(heads(att.gate))).transpose(1, 2).reshape_as(token)
            token = token + att.output(y)
            h = block.norm_ffn(token)
            token = token + block.ffn[3](block.ffn[1](block.ffn[0](h)))
        return token

    def forward(self, ranker, batch, generator, shuffled):
        token = self.causal_tokens(ranker, batch)
        history = batch.history_unit
        length = history.shape[1]
        valid = batch.history_mask[:, 1:] & batch.history_has_embedding[:, :-1]
        # Sample up to eight transitions per feed with no dependence on labels or item identity.
        noise = torch.rand(valid.shape, generator=generator, device=token.device)
        index = noise.masked_fill(~valid, -1).topk(min(8, length-1), dim=1).indices
        owner = torch.arange(len(history), device=token.device)[:, None].expand_as(index)
        selected = valid.gather(1, index)
        owner, index = owner[selected], index[selected]
        if len(owner) < 2:
            return token.sum() * 0
        targets = history[owner, index].detach().float()
        q = F.normalize(self.query(token[owner, index+1]).float(), dim=-1)
        category = batch.history_category[owner, index]
        # Match alternatives on category. Each query competes only with other feeds or with its own target.
        same_category = category[:, None] == category[None, :]
        candidates = same_category & (owner[:, None] != owner[None, :])
        idx = torch.arange(len(owner), device=token.device)
        keep = candidates.any(1)
        if not keep.any():
            return q.sum() * 0
        neg_random = torch.rand(candidates.shape, generator=generator, device=token.device)
        replacement = neg_random.masked_fill(~candidates, -1).argmax(1)
        # Exactly the same softmax denominator for real and category-matched randomized supervision.
        candidates[idx, idx] = True
        truth = replacement if shuffled else idx
        logits = (q @ targets.T / 0.08).masked_fill(~candidates, -1e4)
        return F.cross_entropy(logits[keep], truth[keep])
