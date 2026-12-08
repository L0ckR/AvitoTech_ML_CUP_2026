"""Add trained semantic prefix embeddings to the released ranker's category tokens."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from neural_model import HistoryRanker


CODES_PER_LEVEL = 64


class _TokenCategories(NamedTuple):
    category: torch.Tensor
    sid: torch.Tensor
    padding: torch.Tensor


class _CategoryWithPrefixes(nn.Module):
    """Use the base category parameter at its original state_dict key."""

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.padding_idx = original.padding_idx
        width = self.weight.shape[1]
        # Supplying _weight skips nn.Embedding's random reset_parameters().
        self.first_sid = nn.Embedding(
            CODES_PER_LEVEL + 1,
            width,
            padding_idx=0,
            _weight=self.weight.new_zeros((CODES_PER_LEVEL + 1, width)),
        )
        pairs = CODES_PER_LEVEL**2 + 1
        self.full_sid = nn.Embedding(
            pairs, width, padding_idx=0, _weight=self.weight.new_zeros((pairs, width))
        )

    def forward(self, inputs):
        if isinstance(inputs, torch.Tensor):
            return F.embedding(inputs, self.weight, self.padding_idx)
        category, sid, padding = inputs
        if sid.shape != (*category.shape, 2) or padding.shape != category.shape:
            raise ValueError("SID and padding must align with the base category tensor")
        if sid.dtype != torch.int64 or padding.dtype != torch.bool:
            raise TypeError("SID must be int64 and padding must be boolean")
        sid = sid.masked_fill(padding[..., None], -1)
        c1, c2 = sid.unbind(-1)
        first = c1 + 1
        full = torch.where(
            (c1 >= 0) & (c2 >= 0), c1 * CODES_PER_LEVEL + c2 + 1, 0
        )
        # Route invalid unpadded codes to an out-of-bounds index. In particular,
        # an invalid c2=64 must never alias the next prefix's c2=0.
        invalid = (c2 < -1) | (c2 >= CODES_PER_LEVEL)
        full = full.masked_fill(invalid, self.full_sid.num_embeddings)
        base = F.embedding(category, self.weight, self.padding_idx)
        return base + self.first_sid(first) + self.full_sid(full)


class SIDRanker(HistoryRanker):
    """HistoryRanker with tied 64-way and 4096-way token tables, plus unknowns.

    Batches add candidate_sid and history_sid, each int64 with last dimension
    (c1, c2). A missing c1 suppresses both terms. A missing c2 suppresses only
    the full-prefix term. Padding suppresses both, even if codes are supplied.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.category = _CategoryWithPrefixes(self.category)

    def load_baseline_state_dict(self, state_dict):
        """Strictly load a vanilla HistoryRanker, resetting both SID tables to zero."""
        keys = ("category.first_sid.weight", "category.full_sid.weight")
        if any(key in state_dict for key in keys):
            raise ValueError("Use load_state_dict for a checkpoint that already contains SID tables")
        payload = dict(state_dict)
        weights = self.state_dict()
        for key in keys:
            payload[key] = torch.zeros_like(weights[key])
        return self.load_state_dict(payload, strict=True)

    def forward(self, batch):
        # The inherited forward reads both category keys only for category
        # lookup. Pass explicit per-call data; the entire encoder/head stays
        # shared with HistoryRanker and simultaneous calls share no batch state.
        tokens = dict(batch)
        for kind in ("candidate", "history"):
            key = f"{kind}_category"
            tokens[key] = _TokenCategories(batch[key], batch[f"{kind}_sid"], batch[f"{kind}_padding"])
        return super().forward(tokens)
