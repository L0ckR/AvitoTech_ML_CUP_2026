"""Fixed near-tie gate and antisymmetric pair features for H1."""

import numpy as np


FEATURES = ["nn_mean_rank_percentile_difference", "nn_mean_robust_raw_difference",
            "catboost_robust_raw_difference", "catboost_rank_percentile_difference",
            "lightgbm_robust_raw_difference", "lightgbm_rank_percentile_difference"]


def group_folds(feed_ids, users, folds=3, seed=20261117):
    ids, users = np.asarray(feed_ids, dtype=np.int64), np.asarray(users, dtype=np.int64)
    groups = np.where(users > 0, users, -ids - 1)
    shuffled = np.random.default_rng(seed).permutation(np.unique(groups))
    mapping = {int(group): fold for fold, values in enumerate(np.array_split(shuffled, folds)) for group in values}
    return np.asarray([mapping[int(group)] for group in groups], dtype=np.int8), groups


def ranks(scores, items):
    order = np.lexsort((items, -np.asarray(scores)))
    result = np.empty(len(order), dtype=np.float64)
    result[order] = np.arange(len(order), 0, -1)
    return result


def feed_geometry(nn, catboost, lightgbm, items):
    """Return main-ensemble order, gate pairs, and label-free pair features."""
    nn = np.asarray(nn, dtype=np.float64)
    items = np.asarray(items)
    count = len(items)
    if nn.ndim != 2 or nn.shape[0] != count or count == 0:
        raise ValueError("Expected nonempty [candidates,seeds] NN scores")
    if not all(np.isfinite(value).all() for value in (nn, catboost, lightgbm)):
        raise ValueError("Nonfinite base scores")
    nn_rank = np.column_stack([ranks(nn[:, seed], items) for seed in range(nn.shape[1])])
    mean_rank = nn_rank.mean(axis=1)
    order = np.lexsort((items, -mean_rank))
    gaps = mean_rank[order[:-1]] - mean_rank[order[1:]]
    cutoff = float(np.quantile(gaps, .25)) if len(gaps) else 0.
    pairs = np.asarray([(order[i], order[i + 1]) for i in range(0, min(30, count) - 1, 2)
                        if mean_rank[order[i]] - mean_rank[order[i + 1]] <= cutoff], dtype=np.int64).reshape(-1, 2)
    q = np.quantile(nn, [.1, .9], axis=0)
    nn_scale = np.maximum(q[1] - q[0], 1e-6)
    catboost, lightgbm = np.asarray(catboost), np.asarray(lightgbm)
    cb_scale = max(float(np.diff(np.quantile(catboost, [.1, .9]))[0]), 1e-6)
    lgb_scale = max(float(np.diff(np.quantile(lightgbm, [.1, .9]))[0]), 1e-6)
    a, b = pairs.T
    features = np.column_stack([
        (mean_rank[a] - mean_rank[b]) / count,
        np.clip((nn[a] - nn[b]) / nn_scale, -10, 10).mean(axis=1),
        np.clip((catboost[a] - catboost[b]) / cb_scale, -10, 10),
        (ranks(catboost, items)[a] - ranks(catboost, items)[b]) / count,
        np.clip((lightgbm[a] - lightgbm[b]) / lgb_scale, -10, 10),
        (ranks(lightgbm, items)[a] - ranks(lightgbm, items)[b]) / count,
    ])
    audit = {"candidate_count": count, "preordinal_adjacent_ties": int((gaps == 0).sum()),
             "adjacent_gaps": len(gaps), "eligible_pairs": len(pairs), "gap_q25": cutoff}
    return order, pairs, features, audit


def swapped_scores(order, pairs, decisions):
    """Apply disjoint pair decisions to the original order and emit unique ranks."""
    result = np.empty(len(order), dtype=np.float32)
    result[order] = np.arange(len(order), 0, -1, dtype=np.float32)
    swaps = np.asarray(decisions) < 0
    for a, b in pairs[swaps]:
        result[a], result[b] = result[b], result[a]
    return result


def mirrored_training_pairs(features, pairs, targets):
    """Drop equal-label pairs; each informative feed receives total weight one."""
    targets = np.asarray(targets)
    a, b = pairs.T
    eligible = targets[a] != targets[b]
    x = features[eligible]
    y = (targets[a[eligible]] > targets[b[eligible]]).astype(np.int8)
    count = len(y)
    if not count:
        return np.empty((0, len(FEATURES))), np.empty(0, dtype=np.int8), np.empty(0)
    return np.concatenate((x, -x)), np.r_[y, 1 - y], np.full(2 * count, 1 / (2 * count))
