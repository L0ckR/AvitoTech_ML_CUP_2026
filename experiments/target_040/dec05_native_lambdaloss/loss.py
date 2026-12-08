"""Full-list binary swap weights with the organizer's pessimistic tie order."""

import numpy as np
import torch
import torch.nn.functional as F
from avito_ranker.training.loss import listwise_loss

PAIR_SCALE = 12.0
CE_WEIGHT = 0.70


def lambda_loss(scores, target, mask, logical_feeds):
    s = scores.float().masked_fill(~mask, 0)
    clicked = (target > 0) & mask
    skipped = ~clicked & mask
    with torch.no_grad():
        # Stable sorts put equally scored unclicked real candidates first.
        tie_order = clicked.to(torch.int32).argsort(dim=1, stable=True)
        ordered_score = s.masked_fill(~mask, -torch.inf).gather(1, tie_order)
        order = tie_order.gather(
            1, ordered_score.argsort(dim=1, descending=True, stable=True)
        )
        discounts = (
            torch.arange(2, 2 + s.shape[1], device=s.device, dtype=torch.float32)
            .log2()
            .reciprocal()
        )
        dcg = torch.empty_like(s).scatter_(1, order, discounts.expand_as(s))
        npos = clicked.sum(1)
        ideal = F.pad(discounts.cumsum(0), (1, 0))[npos].clamp_min(1)
        weight = (dcg.unsqueeze(2) - dcg.unsqueeze(1)).abs() / ideal[:, None, None]
        weight *= clicked.unsqueeze(2) & skipped.unsqueeze(1)
        count = (npos * skipped.sum(1)).clamp_min(1)
    logistic = F.softplus(s.unsqueeze(1) - s.unsqueeze(2))
    return ((logistic * weight).sum((1, 2)) / count).sum() * PAIR_SCALE / logical_feeds


def hybrid(scores, target, mask, logical_feeds):
    return CE_WEIGHT * listwise_loss(scores, target, mask, logical_feeds) + (
        1 - CE_WEIGHT
    ) * lambda_loss(scores, target, mask, logical_feeds)


def smoke():
    # Padded scores exceed all real scores. Tied positives/negatives must follow organizer order.
    initial = np.array(
        [
            [0.7, 0.7, -0.5, 2.0, 50.0],
            [1.0, 0.0, -0.25, 30.0, 20.0],
            [0.0, 0.5, 10.0, 20.0, 5.0],
            [-1, 2, 3, 5, 8],
        ],
        dtype="f4",
    )
    labels = np.array(
        [[1, 0, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 0, 0, 0]], dtype="f4"
    )
    lengths = [4, 3, 2, 2]
    keep = np.arange(5) < np.array(lengths)[:, None]
    s = torch.tensor(initial, requires_grad=True)
    y = torch.tensor(labels)
    mask = torch.tensor(keep)
    actual = lambda_loss(s, y, mask, 64)
    grad = torch.autograd.grad(actual, s)[0].numpy()
    hand = np.zeros_like(initial, dtype="f8")
    expected = 0.0
    for z, m in enumerate(lengths):
        rank = np.lexsort((labels[z, :m], -initial[z, :m]))
        gains = labels[z, rank]
        discounts = 1.0 / np.log2(np.arange(m) + 2.0)
        k = int(gains.sum())
        if not 0 < k < m:
            continue
        initial_dcg = np.dot(discounts, gains)
        for i in np.flatnonzero(gains):
            for j in np.flatnonzero(gains == 0):
                swapped = gains.copy()
                swapped[i], swapped[j] = swapped[j], swapped[i]
                scale = (
                    abs(np.dot(discounts, swapped) - initial_dcg)
                    / discounts[:k].sum()
                    * PAIR_SCALE
                    / (k * (m - k) * 64)
                )
                diff = float(initial[z, rank[j]] - initial[z, rank[i]])
                expected += scale * np.logaddexp(0.0, diff)
                derivative = scale / (1 + np.exp(-diff))
                hand[z, rank[i]] -= derivative
                hand[z, rank[j]] += derivative
    np.testing.assert_allclose(actual.item(), expected, atol=1e-8)
    np.testing.assert_allclose(grad, hand, atol=1e-8)
    assert not grad[~keep].any()
    whole = hybrid(s, y, mask, 64)
    halves = hybrid(s[:2], y[:2], mask[:2], 64) + hybrid(s[2:], y[2:], mask[2:], 64)
    torch.testing.assert_close(whole, halves)
    torch.testing.assert_close(
        torch.autograd.grad(whole, s)[0], torch.autograd.grad(halves, s)[0]
    )
    return {
        "actual_scaled_lambda": actual.item(),
        "exhaustive_scaled_lambda": expected,
        "max_gradient_error": float(np.max(np.abs(grad - hand))),
        "logits": initial.tolist(),
        "target": labels.tolist(),
        "lengths": lengths,
    }
