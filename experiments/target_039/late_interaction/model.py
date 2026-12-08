"""Candidate-conditioned event comparison with a zero-initialized r02 residual."""

import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
ROOT = next(path for path in (HERE, *HERE.parents) if (path / "neural_model.py").is_file())
sys.path.insert(0, str(ROOT))
from neural_model import HistoryRanker

AGE_EDGES = (8, 32, 128)
EVENT_TYPES = 11


def masked_pool(logits, exp_logits, groups, valid, group_count):
    """Compute separate log-mean-exp, peak and support per group of events."""
    indices = groups.expand_as(logits)
    keep = valid.expand_as(logits)
    shape = (*logits.shape[:-1], group_count)
    count = logits.new_zeros(shape).scatter_add(-1, indices, keep.to(logits.dtype))
    peak = logits.new_full(shape, -8.0).scatter_reduce(
        -1, indices, logits.masked_fill(~keep, -8), reduce="amax"
    )
    total = logits.new_zeros(shape).scatter_add(-1, indices, exp_logits.masked_fill(~keep, 0))
    average = (total / count.clamp_min(1)).clamp_min(1e-12).log()
    empty = count == 0
    return torch.cat((peak.masked_fill(empty, 0), average.masked_fill(empty, 0), count.log1p()), -1)


class EventLateInteraction(nn.Module):
    """Compare each candidate with raw event embeddings and pool conditional evidence."""

    def __init__(self, dimension, *, heads=4, value_width=8, candidate_chunk=32, event_limit=256, recompute=True):
        super().__init__()
        if heads < 1 or dimension < 1 or value_width < 1 or candidate_chunk < 1 or event_limit < 1:
            raise ValueError("Late-interaction dimensions must be positive")
        self.heads = heads
        self.head_width = math.ceil(dimension / heads)
        self.value_width = value_width
        self.candidate_chunk = candidate_chunk
        self.event_limit = event_limit
        self.recompute = recompute
        head_size = heads * self.head_width
        self.query = nn.Linear(dimension, head_size, bias=False)
        self.key = nn.Linear(dimension, head_size, bias=False)
        geometry = torch.arange(head_size) % dimension
        initial = torch.eye(dimension)[geometry]
        with torch.no_grad():
            self.query.weight.copy_(initial)
            self.key.weight.copy_(initial)

        self.value = nn.Linear(dimension, heads * value_width, bias=False)
        self.value_type = nn.Embedding(EVENT_TYPES, heads * value_width, padding_idx=0)
        self.value_source = nn.Embedding(128, heads * value_width, padding_idx=0)
        self.type_bias = nn.Embedding(EVENT_TYPES, heads, padding_idx=0)
        self.source_bias = nn.Embedding(128, heads, padding_idx=0)
        age_edges = [end for end in AGE_EDGES if end < event_limit]
        self.age_bias = nn.Embedding(len(age_edges) + 1, heads)
        self.same_category_bias = nn.Parameter(torch.zeros(heads))
        nn.init.zeros_(self.type_bias.weight)
        nn.init.zeros_(self.source_bias.weight)
        nn.init.zeros_(self.age_bias.weight)
        self.register_buffer("age_edges", torch.tensor(age_edges, dtype=torch.long), persistent=False)

        groups = self.age_bias.num_embeddings + EVENT_TYPES + 2
        inputs = heads * (self.head_width + (3 * groups) + (2 * value_width))
        self.head = nn.Sequential(nn.LayerNorm(inputs), nn.Linear(inputs, 96), nn.GELU(), nn.Linear(96, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def split_heads(self, tensor, width):
        return tensor.reshape(*tensor.shape[:-1], self.heads, width).transpose(1, 2)

    def event_geometry(self, batch, history):
        event_type = batch["history_type"]
        event_type = event_type.masked_fill((event_type < 1) | (event_type >= EVENT_TYPES), 0)
        source = batch["history_source"]
        age = torch.bucketize(torch.arange(history.shape[1], device=history.device), self.age_edges, right=True)
        keys = F.normalize(self.split_heads(self.key(history), self.head_width).float(), dim=-1, eps=1e-6)
        values = self.value(history) + self.value_type(event_type) + self.value_source(source)
        values = self.split_heads(values, self.value_width)
        bias = self.type_bias(event_type) + self.source_bias(source) + self.age_bias(age)[None]
        return keys, values, bias.transpose(1, 2).unsqueeze(2), event_type, age

    def candidate_chunk_score(self, query, keys, values, bias, known, age, event_type, item_cat, history_cat):
        same = (item_cat[:, :, None] == history_cat[:, None, :]) & (item_cat[:, :, None] > 0)
        same = same.unsqueeze(1)
        affinity = (query @ keys.transpose(-1, -2)).float()
        affinity = (3 * affinity + bias.float() + same * self.same_category_bias[None, :, None, None]).clamp(-8, 8)
        mass = affinity.exp()
        valid = known[:, None, None, :]
        age_features = masked_pool(affinity, mass, age[None, None, None, :], valid, self.age_bias.num_embeddings)
        type_features = masked_pool(affinity, mass, event_type[:, None, None, :], valid, EVENT_TYPES)
        category_features = masked_pool(affinity, mass, same.long(), valid, 2)
        all_weights = mass.masked_fill(~valid, 0)
        same_weights = all_weights.masked_fill(~same, 0)
        context = []
        for weights in (all_weights, same_weights):
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
            context.append(weights @ values.float())
        joint = torch.cat((query, age_features, type_features, category_features, *context), -1)
        return self.head(joint.transpose(1, 2).flatten(2)).squeeze(-1)

    def forward(self, batch):
        if batch["history_padding"].shape[1] > self.event_limit:
            batch = {
                name: value[:, : self.event_limit] if name.startswith("history_") else value
                for name, value in batch.items()
            }
        raw_candidate, raw_history = batch["candidate_embeddings"], batch["history_embeddings"]
        shape = raw_candidate.shape[:2]
        if shape[1] == 0 or raw_history.shape[1] == 0:
            return raw_candidate.new_zeros(shape)
        known = ~batch["history_padding"] & raw_history.ne(0).any(-1)
        candidate_present = ~batch["candidate_padding"] & raw_candidate.ne(0).any(-1)
        candidate = F.normalize(raw_candidate.float(), dim=-1, eps=1e-6)
        history = F.normalize(raw_history.float(), dim=-1, eps=1e-6)
        query = F.normalize(self.split_heads(self.query(candidate), self.head_width).float(), dim=-1, eps=1e-6)
        keys, values, bias, event_type, age = self.event_geometry(batch, history)
        parts = []
        for start in range(0, shape[1], self.candidate_chunk):
            end = start + self.candidate_chunk
            inputs = (
                query[:, :, start:end], keys, values, bias, known, age, event_type,
                batch["candidate_category"][:, start:end], batch["history_category"],
            )
            if self.recompute and self.training and torch.is_grad_enabled():
                parts.append(checkpoint(self.candidate_chunk_score, *inputs, use_reentrant=False))
            else:
                parts.append(self.candidate_chunk_score(*inputs))
        output = torch.cat(parts, dim=1)
        return output.masked_fill(~candidate_present | ~known.any(-1, keepdim=True), 0)


class LateInteractionRanker(HistoryRanker):
    """Preserve the original r02 path and add learned event-to-item scores."""

    def __init__(self, *args, candidate_chunk=32, event_limit=256, recompute=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.interaction = EventLateInteraction(
            self.embedding_dim, candidate_chunk=candidate_chunk, event_limit=event_limit, recompute=recompute,
        )

    def forward(self, batch):
        score = super().forward(batch)
        return score + self.interaction(batch).to(score.dtype)


def from_checkpoint(checkpoint, *, seed=666, candidate_chunk=32, event_limit=256, recompute=True):
    """Construct from an archived r02 or a saved late-interaction checkpoint."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = LateInteractionRanker(
            **checkpoint["model_params"], candidate_chunk=candidate_chunk,
            event_limit=checkpoint.get("late_interaction_history", event_limit), recompute=recompute,
        )
    state = checkpoint["state_dict"]
    if checkpoint.get("late_interaction") == 1:
        model.load_state_dict(state, strict=True)
        return model
    if checkpoint.get("late_interaction") is not None:
        raise ValueError("Unrecognized late-interaction checkpoint")
    parameters = model.state_dict()
    baseline = {key for key in parameters if not key.startswith("interaction.")}
    if set(state) != baseline:
        raise ValueError("Warm checkpoint has unrecognized r02 weights")
    model.load_state_dict({**parameters, **state}, strict=True)
    return model


def save_state(checkpoint, model):
    return {
        **checkpoint, "late_interaction": 1, "late_interaction_history": model.interaction.event_limit,
        "state_dict": model.state_dict(),
    }
