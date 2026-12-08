"""Causal next-listing supervision from every eligible transition in a source batch."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .objective import HistoryObjective


NEGATIVES = 8


@dataclass
class Transitions:
    feed: np.ndarray
    slot: np.ndarray
    alternatives: np.ndarray
    valid: np.ndarray

    def tensors(self, device):
        return tuple(torch.as_tensor(x, device=device) for x in
                     (self.feed, self.slot, self.alternatives, self.valid))


def history_items(src, block):
    s = block.s
    ids = src.values("hist_item_id", src.ranges(s.part)[2])
    valid = np.arange(s.hidx.shape[1])[None, :] < s.hlen[:, None]
    padded = np.zeros(valid.shape, ids.dtype)
    padded[valid] = ids
    return padded


def transitions(s, padded_ids, take, seed):
    items = padded_ids[take]
    eligible = ((np.arange(items.shape[1] - 1) + 1 < s.hlen[take, None])
                & (s.hidx[take, :-1] >= 0) & (s.htype[take, :-1] == 1)
                & (s.hsource[take, :-1] == 1) & (items[:, :-1] != items[:, 1:]))
    feed, slot = np.nonzero(eligible)
    item, category = items[feed, slot], s.hcat[take[feed], slot]
    buyer = s.uid[take[feed]]
    owner = np.where(buyer > 0, buyer.astype("i8"), -1 - feed)
    rng = np.random.default_rng(seed)
    perm = np.lexsort((rng.random(len(feed)), category))
    alternatives = np.repeat(np.arange(len(feed))[:, None], NEGATIVES + 1, axis=1)
    valid = np.zeros(alternatives.shape, bool)
    valid[:, 0] = True
    boundaries = np.r_[0, np.flatnonzero(np.diff(category[perm])) + 1, len(perm)]
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        n = end - start
        if n < 2:
            continue
        members = perm[start:end]
        k = min(NEGATIVES, n - 1)
        # Choose distinct occurrences uniformly by rotating the randomized category roster.
        steps = rng.choice(n - 1, k, replace=False) + 1
        negatives = members[(np.arange(n)[:, None] + steps) % n]
        candidate_items = item[negatives]
        legal = (owner[members, None] != owner[negatives]) & (item[members, None] != candidate_items)
        for j in range(1, k):
            legal[:, j] &= ~(candidate_items[:, j, None] == candidate_items[:, :j]).any(axis=1)
        alternatives[members, 1:k+1] = negatives
        valid[members, 1:k+1] = legal
    return Transitions(feed, slot, alternatives, valid)


class DenseHistoryObjective(HistoryObjective):
    def forward(self, ranker, batch, selected, shuffled, max_feeds):
        feed, slot, alternatives, valid = selected
        if not len(feed):
            return self.query.weight.sum() * 0, feed.new_zeros(())
        tokens = self.causal_tokens(ranker, batch)
        q = F.normalize(self.query(tokens[feed, slot + 1]).float(), dim=-1)
        target = batch.history_unit[feed, slot].detach()
        valid = valid & batch.history_has_embedding[feed, slot][alternatives]
        keep = valid[:, 0] & valid[:, 1:].any(1)
        truth = 1 + valid[:, 1:].to(torch.int32).argmax(1) if shuffled else torch.zeros_like(feed)
        logits = torch.einsum("qd,qkd->qk", q, target[alternatives]).float().div(.08).masked_fill(~valid, -1e4)
        per_target = F.cross_entropy(logits, truth, reduction="none") * keep
        # A 256-event history receives the same total weight as a short history with a target.
        per_feed = per_target.new_zeros(len(batch.history_length)).scatter_add_(0, feed, keep.float())
        return (per_target / per_feed[feed].clamp_min(1)).sum() / max_feeds, keep.sum()


def audit():
    from neural_prepare import write_json
    from ..full_graph.context_blocks import CONTEXT, ContextBlock
    from ..full_graph.train import make_model
    from ..reference_inputs.blocks import Source, order

    torch.set_num_threads(2)
    torch.manual_seed(26421)
    src = Source("train")
    part = int(order(len(src.n), "train")[0])
    b = ContextBlock(src, part, "cpu", np.zeros(len(CONTEXT), "f4"), np.ones(len(CONTEXT), "f4"))
    s, ids = b.s, history_items(src, b)
    take = np.arange(48)
    batch = b.gather(take)
    obj = DenseHistoryObjective(192)
    ranker = make_model(192, 601, "cpu").eval()
    x = transitions(s, ids, take, 243)
    neg = x.alternatives[:, 1:]
    row, col = np.nonzero(x.valid[:, 1:])
    other = neg[row, col]
    np.testing.assert_array_equal(s.hcat[take[x.feed[row]], x.slot[row]],
                                  s.hcat[take[x.feed[other]], x.slot[other]])
    item = ids[take[x.feed], x.slot]
    users = s.uid[take[x.feed]]
    assert np.all(x.feed[row] != x.feed[other]) and np.all((users[row] == 0) | (users[row] != users[other]))
    assert np.all(item[row] != item[other]) and np.all(item != ids[take[x.feed], x.slot + 1])
    for i, alternatives in enumerate(neg):
        valid_items = item[alternatives[x.valid[i, 1:]]]
        assert len(valid_items) == len(np.unique(valid_items))
    assert len(row) > len(x.feed) > 100
    with torch.no_grad():
        tokens = obj.causal_tokens(ranker, batch)
        lengths = batch.history_length.long()
        cutoff = torch.minimum(torch.full_like(lengths, 4), (lengths-2).clamp_min(0))
        changed = torch.arange(tokens.shape[1])[None, :] <= cutoff[:, None]
        alt = replace(batch, history_unit=batch.history_unit.masked_fill(changed[..., None], 0),
                      history_has_embedding=batch.history_has_embedding & ~changed,
                      history_category=batch.history_category.masked_fill(changed, 0),
                      history_event_type=batch.history_event_type.masked_fill(changed, 0),
                      history_event_source=batch.history_event_source.masked_fill(changed, 0))
        rows = torch.where(batch.history_length >= 2)[0]
        torch.testing.assert_close(tokens[rows, cutoff[rows]+1],
                                   obj.causal_tokens(ranker, alt)[rows, cutoff[rows]+1], rtol=0, atol=0)
    counts, losses = [], []
    for shuffled in (False, True):
        ranker.zero_grad()
        obj.zero_grad()
        loss, count = obj(ranker, batch, x.tensors("cpu"), shuffled, len(take))
        loss.backward()
        assert torch.isfinite(loss) and obj.query.weight.grad.norm() > 0
        assert ranker.history_content.weight.grad.norm() > 0
        counts.append(int(count))
        losses.append(float(loss.detach()))
    assert counts[0] == counts[1] > 100
    record = dict(source_block=part, feeds=len(take), real_and_shuffled_targets=counts, legal_negatives=len(row),
                  causal_queries_compared=len(rows), future_changes_bit_exact=True,
                  other_buyers=True, unique_alternatives=True, category_match=True, losses=losses)
    write_json(Path(__file__).with_name("dense-audit.json"), record)
    print(record)


if __name__ == "__main__":
    audit()
