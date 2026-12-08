"""History and candidate-set ranker with learned inducing tokens."""

import torch
from torch import nn

from neural_model import HistoryRanker


class InducedBlock(nn.Module):
    def __init__(self, width, latent_count, dropout):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(latent_count, width))
        nn.init.normal_(self.queries, std=width ** -0.5)
        # Share the projections for the two directions of a block.
        self.attention = nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
        self.candidate_norm = nn.LayerNorm(width)
        self.latent_norm = nn.LayerNorm(width)
        self.readout_norm = nn.LayerNorm(width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 3 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(3 * width, width),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, candidates, candidate_padding, user, history_memory, history_padding):
        normalized = self.candidate_norm(candidates)
        slots = self.latent_norm(self.queries[None] + user)
        values = torch.cat((user, normalized), dim=1)
        always_valid = torch.zeros_like(candidate_padding[:, :1])
        candidate_keys = torch.cat((always_valid, candidate_padding), dim=1)
        routed, _ = self.attention(slots, values, values, key_padding_mask=candidate_keys, need_weights=False)
        slots = self.latent_norm(slots + self.dropout(routed))
        all_memory = torch.cat((history_memory, slots), dim=1)
        padding = torch.cat((history_padding, always_valid.expand(-1, slots.shape[1])), dim=1)
        update, _ = self.attention(
            self.readout_norm(candidates), all_memory, all_memory, key_padding_mask=padding, need_weights=False,
        )
        candidates = candidates + self.dropout(update)
        candidates = candidates + self.dropout(self.ffn(self.ffn_norm(candidates)))
        return candidates.masked_fill(candidate_padding[..., None], 0.)


class InducedRanker(HistoryRanker):
    """Keep the stock input projections and readout, with a new attention backbone."""

    def __init__(self, feature_count, category_count=128, event_type_count=128,
                 event_source_count=128, history_limit=256, width=128, layers=2,
                 dropout=0.1, embedding_dim=128, latent_count=16, exact_recent=32):
        super().__init__(
            feature_count=feature_count, category_count=category_count, event_type_count=event_type_count,
            event_source_count=event_source_count, history_limit=history_limit, width=width, layers=layers,
            dropout=dropout, embedding_dim=embedding_dim,
        )
        # Initializing the shared layers by the parent keeps their exact RNG
        # initialization. The stock encoder is replaced before optimization.
        del self.encoder
        self.exact_recent = exact_recent
        self.history_queries = nn.Parameter(torch.empty(latent_count, width))
        nn.init.normal_(self.history_queries, std=width ** -0.5)
        self.history_attention = nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
        self.history_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(InducedBlock(width, latent_count, dropout) for _ in range(layers))
        self.output_norm = nn.LayerNorm(width)

    def forward(self, batch):
        candidate, candidate_norm = self._vectors(batch["candidate_embeddings"])
        user, user_norm = self._vectors(batch["user_embedding"])
        history, _ = self._vectors(batch["history_embeddings"])
        numeric = batch["candidate_features"].float()
        candidate_padding, history_padding = batch["candidate_padding"], batch["history_padding"]
        history_length = history.shape[1]
        if history_length > self.history_limit:
            raise ValueError("History exceeds the configured position table")
        candidate_input = self.input_norm(
            self.item(candidate) + self.numeric(numeric) + self.category(batch["candidate_category"])
        )
        history_input = self.input_norm(
            self.item(history) + self.category(batch["history_category"])
            + self.event_type(batch["history_type"]) + self.event_source(batch["history_source"])
            + self.position(torch.arange(history_length, device=history.device))[None]
        )
        user_token = self.input_norm(self.user(user)[:, None])
        always_valid = torch.zeros_like(candidate_padding[:, :1])
        history_tokens = torch.cat((user_token, history_input), dim=1)
        history_keys = torch.cat((always_valid, history_padding), dim=1)
        query = self.history_norm(self.history_queries[None] + user_token)
        history_read, _ = self.history_attention(
            query, history_tokens, history_tokens, key_padding_mask=history_keys, need_weights=False,
        )
        history_latents = self.history_norm(query + history_read)
        memory = torch.cat((user_token, history_input[:, :self.exact_recent], history_latents), dim=1)
        padding = torch.cat((
            always_valid, history_padding[:, :self.exact_recent], always_valid.expand(-1, history_latents.shape[1]),
        ), dim=1)
        contextual = candidate_input.masked_fill(candidate_padding[..., None], 0.)
        for block in self.blocks:
            contextual = block(contextual, candidate_padding, user_token, memory, padding)
        contextual = self.output_norm(contextual)
        user = user[:, None].expand_as(candidate)
        scalar = torch.cat((
            candidate_norm, user_norm[:, None].expand_as(candidate_norm),
            (candidate * user).sum(dim=-1, keepdim=True) / self.embedding_dim,
            (candidate_norm == 0).to(candidate_norm.dtype),
        ), dim=-1)
        features = torch.cat((contextual, candidate_input, candidate, user, candidate * user, numeric, scalar), dim=-1)
        return self.head(features).squeeze(-1).masked_fill(candidate_padding, 0.)
