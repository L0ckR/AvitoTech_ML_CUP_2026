"""Use the ranker's learned attention score to select its 16 history events."""

import torch
from torch.nn import functional as F
from avito_ranker.model.blocks import HistoryRetrieval


class AlignedRetrieval(HistoryRetrieval):
    """Same parameters and value function as the MIT reference HistoryRetrieval."""

    def forward(self, candidate, history, history_has_embedding, event_type, event_source,
                cosine, candidate_no_embedding):
        ckey = self.key(candidate)
        hkey = self.key(history)
        with torch.autocast(candidate.device.type, enabled=False):
            q, k = ckey.float(), hkey.float()
            # Factorising squared distance avoids a [feeds, candidates, history, 64] tensor.
            dot = torch.bmm(q, k.transpose(1, 2))
            distance = q.square().sum(-1, keepdim=True) + k.square().sum(-1)[:, None, :] - 2 * dot
            relevance = self.similarity_scale * cosine.float() - distance
            relevance = relevance + self.type_bias(event_type).squeeze(-1)[:, None, :]
            valid = history_has_embedding[:, None, :] & ~candidate_no_embedding[:, :, None]
            logits, slots = relevance.masked_fill(~valid, -torch.inf).topk(
                min(self.n_slots, history.shape[1]), dim=-1)
            sink = self.sink.expand(*logits.shape[:2], 1)
            weights = torch.cat((sink, logits), dim=-1).softmax(-1)[..., 1:]

        feeds = torch.arange(len(history), device=history.device)[:, None, None]
        difference = ckey[:, :, None, :] - hkey[feeds, slots]
        bucket = (slots.float() + 1).log2().long().clamp_max(self.N_RECENCY_BUCKETS - 1)
        value = (self.event_type(event_type[feeds, slots]) + self.event_source(event_source[feeds, slots])
                 + self.recency(bucket) + self.difference_out(self.dropout(F.relu(self.difference_in(difference)))))
        value = self.value_norm(value)
        return self.output((weights[..., None].to(value.dtype) * value).sum(2))


def align(model):
    original = model.retrieval
    new = AlignedRetrieval(original.output.out_features, original.n_slots, original.dropout.p)
    new.load_state_dict(original.state_dict(), strict=True)
    model.retrieval = new.to(original.output.weight.device)
    return model
