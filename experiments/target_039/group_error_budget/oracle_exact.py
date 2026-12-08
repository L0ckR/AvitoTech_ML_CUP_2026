"""Exact binary DCG when group slots are free and each group's original order is fixed."""

from math import prod

import numpy as np


def best_group_dcg(groups, labels, discounts=None):
    """Find the optimal interleaving of the groups, given labels in the original order.

    Each positive and the negatives that precede it since the previous positive
    form a job. For any interleaving of the original rows, execute these jobs
    consecutively in the order its positives were reached. Each positive now
    needs no more preceding rows: every row of every job completed so far was
    already needed by the original interleaving. Negatives after a group's
    last positive can all be appended at the end.

    The DP state records the number of jobs completed in each chain. Its total
    elapsed time is fixed. Any chain with a completed job can supply the last
    positive; maximize over these predecessors and add its position discount.
    """
    groups = np.asarray(groups)
    labels = np.asarray(labels)
    if groups.ndim != 1 or labels.shape != groups.shape or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected one group and one binary label per candidate")
    if discounts is None:
        discounts = 1.0 / np.log2(2.0 + np.arange(len(labels)))
    discounts = np.asarray(discounts, dtype=np.float64)
    if (discounts.shape != labels.shape or not np.isfinite(discounts).all()
            or np.any(discounts < 0) or np.any(np.diff(discounts) > 0)):
        raise ValueError("Discounts must be aligned, finite, nonnegative and nonincreasing")
    if not np.any(labels):
        return 0.0

    chains = []
    singletons = []
    for group in np.unique(groups[labels.astype(bool)]):
        positions = np.flatnonzero(labels[groups == group]) + 1
        if len(positions) == 1:
            singletons.append(positions[0])
        else:
            chains.append(positions)
    if singletons:
        # Distinct one-positive groups can be visited by ascending job length.
        # Exchanging an inverted pair shortens every intervening completion time.
        chains.append(np.cumsum(sorted(singletons)))
    if len(chains) == 1:
        return float(discounts[chains[0] - 1].sum())

    sizes = [len(chain) + 1 for chain in chains]
    number_states = prod(sizes)
    state_ids = np.arange(number_states)
    elapsed = np.zeros(number_states, dtype=np.int64)
    depth = np.zeros_like(elapsed)
    strides = []
    stride = 1
    for chain, size in zip(chains, sizes, strict=True):
        completed = (state_ids // stride) % size
        elapsed += np.r_[0, chain][completed]
        depth += completed
        strides.append(stride)
        stride *= size

    best = np.zeros(number_states, dtype=np.float64)
    for jobs in range(1, int(depth[-1]) + 1):
        level = np.flatnonzero(depth == jobs)
        predecessors = np.full(len(level), -np.inf)
        for stride, size in zip(strides, sizes, strict=True):
            eligible = (level // stride) % size > 0
            previous = level[eligible] - stride
            predecessors[eligible] = np.maximum(predecessors[eligible], best[previous])
        best[level] = predecessors + discounts[elapsed[level] - 1]
    return float(best[-1])
