"""History-aware Avito ranker built from PyTorch TransformerEncoder layers.

Architecture reference: https://habr.com/ru/companies/avito/articles/1090584/
ListMLE: Xia et al., ICML 2008. Randomized ties follow the allRank convention:
https://github.com/allegro/allRank/blob/master/allrank/models/losses/listMLE.py
The loss below is an independent log-cumulative-sum implementation.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class HistoryRanker(nn.Module):
    """Score candidates using history, candidate context and original features.

    Batch keys: candidate_embeddings [B,N,128], candidate_features [B,N,F],
    candidate_category [B,N], candidate_padding [B,N], user_embedding [B,128],
    history_embeddings [B,H,128], history_category/type/source [B,H], and
    history_padding [B,H]. Padding masks are boolean, True means padding.
    History is newest first. Candidate order carries no positional signal.
    Categorical counts are table sizes, including code 0 for unknown values.
    """

    def __init__(
        self, feature_count, category_count=128, event_type_count=128,
        event_source_count=128, history_limit=64, width=128, layers=2,
        dropout=0.1, embedding_dim=128,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.history_limit = history_limit
        self.item = nn.Linear(embedding_dim, width)
        self.user = nn.Linear(embedding_dim, width)
        self.numeric = nn.Linear(feature_count, width)
        self.category = nn.Embedding(category_count, width, padding_idx=0)
        self.event_type = nn.Embedding(event_type_count, width, padding_idx=0)
        self.event_source = nn.Embedding(event_source_count, width, padding_idx=0)
        self.position = nn.Embedding(history_limit, width)
        self.input_norm = nn.LayerNorm(width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=4 * width,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=layers, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        # Initialize copied encoder layers independently, as PyTorch recommends.
        for block in self.encoder.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.head = nn.Sequential(
            nn.Linear(2 * width + 3 * embedding_dim + feature_count + 4, 2 * width),
            nn.LayerNorm(2 * width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1),
        )

    def _vectors(self, values):
        values = values.float()
        norms = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
        # Keep direction and magnitude separately; a missing vector stays zero.
        direction = F.normalize(values, dim=-1) * math.sqrt(self.embedding_dim)
        return direction, torch.log1p(norms) / 8

    def _candidate_context(self, contextual, padding):
        return contextual

    def forward(self, batch):
        candidate, candidate_norm = self._vectors(batch["candidate_embeddings"])
        user, user_norm = self._vectors(batch["user_embedding"])
        history, _ = self._vectors(batch["history_embeddings"])
        numeric = batch["candidate_features"].float()
        history_length = history.shape[1]
        if history_length > self.history_limit:
            raise ValueError("History exceeds the configured position table")

        candidates = (
            self.item(candidate) + self.numeric(numeric)
            + self.category(batch["candidate_category"])
        )
        histories = (
            self.item(history) + self.category(batch["history_category"])
            + self.event_type(batch["history_type"])
            + self.event_source(batch["history_source"])
            + self.position(torch.arange(history_length, device=history.device))[None]
        )
        tokens = self.input_norm(torch.cat((self.user(user)[:, None], histories, candidates), dim=1))
        prefix = history_length + 1
        length = tokens.shape[1]
        attention_mask = torch.zeros((length, length), dtype=torch.bool, device=tokens.device)
        attention_mask[:prefix, prefix:] = True
        # The always-present user token keeps every attention row well-defined,
        # including empty histories and batches containing padded candidates.
        padding = torch.cat((
            torch.zeros((len(tokens), 1), dtype=torch.bool, device=tokens.device),
            batch["history_padding"], batch["candidate_padding"],
        ), dim=1)
        contextual = self.encoder(tokens, mask=attention_mask, src_key_padding_mask=padding)[:, prefix:]
        contextual = self._candidate_context(contextual, batch["candidate_padding"])
        user = user[:, None].expand_as(candidate)
        scalar = torch.cat((
            candidate_norm,
            user_norm[:, None].expand_as(candidate_norm),
            (candidate * user).sum(dim=-1, keepdim=True) / self.embedding_dim,
            (candidate_norm == 0).to(candidate_norm.dtype),
        ), dim=-1)
        # The head can use all embedding coordinates and tabular features
        # directly, without requiring the Transformer to preserve them.
        features = torch.cat((
            contextual, tokens[:, prefix:], candidate, user, candidate * user,
            numeric, scalar,
        ), dim=-1)
        return self.head(features).squeeze(-1).masked_fill(batch["candidate_padding"], 0)


def ranking_loss(logits, targets, padding, kind="listmle"):
    """Mean per-feed ListMLE sum, with uniformly random ordering of label ties.

    Padded candidates contribute no loss or gradient. Original production
    position never breaks label ties. Float32 accumulation is safe under AMP.
    ListNet-style cross-entropy uses normalized positive labels, not softmax
    of binary labels; no-positive feeds are excluded. BCE uses valid rows.
    """
    logits, targets = logits.float(), targets.float()
    valid = ~padding
    if kind == "bce":
        losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return losses.masked_fill(padding, 0).sum() / valid.sum().clamp_min(1)
    if kind == "ndcg":
        return ndcg_loss(logits, targets, padding)
    if kind == "listnet":
        positive = targets.masked_fill(padding, 0)
        count = positive.sum(dim=-1)
        log_probability = F.log_softmax(logits.masked_fill(padding, -1e9), dim=-1)
        per_feed = -(positive * log_probability).sum(dim=-1) / count.clamp_min(1)
        return per_feed.sum() / (count > 0).sum().clamp_min(1)
    if kind != "listmle":
        raise ValueError(f"Unknown ranking loss: {kind}")
    # Binary labels plus noise <1 sort positives first and randomize ties.
    tie_keys = targets + 0.5 * torch.rand_like(logits)
    order = tie_keys.masked_fill(padding, -1).argsort(dim=-1, descending=True)
    ordered_valid = valid.gather(-1, order)
    scores = logits.gather(-1, order).masked_fill(~ordered_valid, -1e9)
    denominator = torch.logcumsumexp(scores.flip(-1), dim=-1).flip(-1)
    losses = (denominator - scores).masked_fill(~ordered_valid, 0)
    return losses.sum(dim=-1).mean()


def ndcg_loss(logits, targets, padding):
    """Combine IDCG-weighted listwise likelihood with a swap-weighted pairwise loss."""
    scores = logits.masked_fill(padding, -1e9)
    positives = (targets > 0) & ~padding
    negatives = (targets == 0) & ~padding
    count = positives.sum(dim=-1)
    discounts = torch.arange(2, scores.shape[-1] + 2, device=scores.device).float().log2().reciprocal()
    ideal = discounts.cumsum(dim=0)[(count - 1).clamp_min(0)]

    # Expected full NDCG ranks candidates by E[target / IDCG]. Keep that target
    # weight instead of normalizing all positive labels in each feed to sum to 1.
    gain = positives / ideal[:, None]
    listwise = -(gain * F.log_softmax(scores, dim=-1)).sum() / gain.sum().clamp_min(1)

    ranks = scores.detach().argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)
    discount = discounts[ranks]
    pairs = positives[:, :, None] & negatives[:, None, :]
    swap = (discount[:, :, None] - discount[:, None, :]).abs() / ideal[:, None, None]
    weight = swap.masked_fill(~pairs, 0)
    pairwise = F.softplus(scores[:, None, :] - scores[:, :, None])
    weighted = (weight * pairwise).sum(dim=(1, 2)) / weight.sum(dim=(1, 2)).clamp_min(1e-8)
    lambda_loss = weighted.sum() / pairs.any(dim=(1, 2)).sum().clamp_min(1)
    return 0.5 * (listwise + lambda_loss)
