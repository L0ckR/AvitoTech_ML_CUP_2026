"""Within-category conditional ranking loss and fixed-category-slot evaluation."""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = next(path for path in (HERE, *HERE.parents) if (path / "neural_model.py").is_file())
sys.path.insert(0, str(ROOT))
from neural_model import ranking_loss

CATEGORY_COUNT = 128
CONDITIONAL_MASS = 0.35


def conditional_listnet(logits, targets, padding, category, category_count=CATEGORY_COUNT):
    """Normalize only within known categories containing both positive and negative items."""
    logits = logits.float()
    known = (~padding) & (category > 0) & (category < category_count)
    index = category.masked_fill(~known, 0)
    positive = known & (targets > 0)
    negative = known & (targets == 0)
    by_category = logits.new_zeros((logits.shape[0], category_count))
    negative_count = by_category.scatter_add(1, index, negative.float())
    eligible = positive & (negative_count.gather(1, index) > 0)

    max_logit = logits.detach().masked_fill(~known, -torch.inf)
    peak = by_category.new_full(by_category.shape, -torch.inf).scatter_reduce(
        1, index, max_logit, reduce="amax"
    )
    center = peak.gather(1, index).masked_fill(~known, 0)
    shifted = (logits - center).masked_fill(~known, -torch.inf)
    groups = by_category.scatter_add(1, index, shifted.exp())
    log_partition = groups.gather(1, index).clamp_min(1).log()
    conditional_nll = (log_partition - shifted.masked_fill(~known, 0)).masked_fill(~eligible, 0)
    count = eligible.sum(1)
    per_feed = conditional_nll.sum(1) / count.clamp_min(1)
    return per_feed.sum() / (count > 0).sum().clamp_min(1)


def experiment_loss(logits, targets, padding, category, arm):
    broad = ranking_loss(logits, targets, padding, kind="listnet")
    if arm == "broad":
        return broad
    if arm == "conditional":
        fine = conditional_listnet(logits, targets, padding, category)
        return (1 - CONDITIONAL_MASS) * broad + CONDITIONAL_MASS * fine
    raise ValueError(f"Unknown late-interaction arm {arm!r}")


def fixed_category_slots(feeds, items, categories, baseline, scores):
    """Use the new order for candidates sharing a category. Preserve the slot pattern."""
    feeds, items, categories, baseline, scores = map(
        np.asarray, (feeds, items, categories, baseline, scores)
    )
    if not (feeds.ndim == 1 and feeds.shape == items.shape == categories.shape == baseline.shape == scores.shape):
        raise ValueError("Candidate metadata and scores must be aligned vectors")
    if not (np.isfinite(baseline).all() and np.isfinite(scores).all()):
        raise ValueError("Scores must be finite")
    original_order = np.lexsort((items, -baseline, feeds))
    ordered_feeds = feeds[original_order]
    if len(feeds) > 1 and (
        (ordered_feeds[1:] == ordered_feeds[:-1])
        & (baseline[original_order[1:]] == baseline[original_order[:-1]])
    ).any():
        raise ValueError("Use unique baseline ranks per feed")

    known = np.flatnonzero(categories > 0)
    key = (categories[known], feeds[known])
    available_slots = np.lexsort((-baseline[known], *key))
    requested_order = np.lexsort((items[known], -scores[known], *key))
    result = baseline.copy()
    result[known[requested_order]] = baseline[known[available_slots]]
    return result
