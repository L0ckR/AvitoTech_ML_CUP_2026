"""Exact full-NDCG plateaus for a one-dimensional score update."""
from dataclasses import dataclass

import numpy as np

LIMIT = 1.0
WIDTH = .08
PENALTY = .01
LEFT = -LIMIT - WIDTH
RIGHT = LIMIT + WIDTH


@dataclass
class Path:
    # Value immediately to the right of LEFT, followed by simultaneous jumps.
    initial: float
    locations: np.ndarray
    changes: np.ndarray


def coalesce(locations, changes):
    if not len(locations):
        return locations, changes
    order = np.argsort(locations, kind="stable")
    locations, changes = locations[order], changes[order]
    starts = np.r_[0, np.flatnonzero(locations[1:] != locations[:-1]) + 1]
    return locations[starts], np.add.reduceat(changes, starts)


def path(base, direction, item, target):
    positive = np.flatnonzero(target)
    if len(positive) == 0:
        return Path(1., np.empty(0), np.empty(0))
    discount = 1. / np.log2(np.arange(len(base)) + 2)
    discount /= discount[:len(positive)].sum()
    initial = 0.
    points, jumps = [], []
    for p in positive:
        gap = base - base[p]
        slope = direction - direction[p]
        varying = slope != 0
        crossing = np.divide(-gap, slope, where=varying, out=np.zeros(len(slope)))
        tied_ahead = (target == 0) | ((target != 0) & (item < item[p]))
        static_ahead = ~varying & ((gap > 0) | ((gap == 0) & tied_ahead))
        ahead = static_ahead | ((slope > 0) & (crossing <= LEFT)) | ((slope < 0) & (crossing > LEFT))
        rank = np.count_nonzero(ahead)
        initial += discount[rank]
        inside = varying & (crossing > LEFT) & (crossing < RIGHT)
        if np.any(inside):
            loc, move = coalesce(crossing[inside], np.sign(slope[inside]).astype('i4'))
            ranks = rank + np.r_[0, np.cumsum(move)]
            assert ranks.min() >= 0 and ranks.max() < len(base)
            points.append(loc)
            jumps.append(np.diff(discount[ranks]))
    if not points:
        return Path(initial, np.empty(0), np.empty(0))
    loc, delta = coalesce(np.concatenate(points), np.concatenate(jumps))
    return Path(initial, loc, delta)


def smoothed_choice(loc, delta, feeds):
    """Maximize the uniform convolution of the exact path minus PENALTY * weight**2."""
    if not len(loc):
        return 0.
    # At each breakpoint the derivative of the integrated step changes at x-h and x+h.
    derivative_steps = delta / (2 * WIDTH * feeds)
    knots, steps = coalesce(np.r_[loc - WIDTH, loc + WIDTH], np.r_[derivative_steps, -derivative_steps])
    left_derivative = steps[knots <= -LIMIT].sum()
    between = (knots > -LIMIT) & (knots < LIMIT)
    edges = np.r_[-LIMIT, knots[between], LIMIT]
    slope = left_derivative + np.r_[0., np.cumsum(steps[between])]
    values = np.r_[0., np.cumsum(slope * np.diff(edges))[:-1]]
    best = np.clip(slope / (2 * PENALTY), edges[:-1], edges[1:])
    quality = values + slope * (best - edges[:-1]) - PENALTY * best**2
    return float(best[np.argmax(quality)])


def maximum(curve):
    initial = curve.initial + curve.changes[curve.locations <= -LIMIT].sum()
    inside = (curve.locations > -LIMIT) & (curve.locations < LIMIT)
    return initial + max(0., np.cumsum(curve.changes[inside]).max(initial=0.))
