"""Utility of including vs excluding an offer when distinct past interests compete for listings."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def assignment_credit(weight):
    h, n = weight.shape
    padded = np.pad(weight.astype(float), ((0, 0), (0, h)))
    _, pick = linear_sum_assignment(padded, maximize=True)
    assigned = padded[np.arange(h), pick]
    spare = np.ones(n + h, bool)
    spare[pick] = False

    # A displaced row a can take b's old listing. Row b must then be accommodated.
    distance = assigned[:, None] - padded[:, pick]
    for b in range(h):
        np.minimum(distance, distance[:, b, None] + distance[b, None, :], out=distance)
    end_cost = assigned - padded[:, spare].max(axis=1)
    drop = (distance + end_cost[None, :]).min(axis=1)
    # To force an unused offer, the initial displaced row can be any row. A shortest
    # path can be simple because an optimal matching has no profitable cycles.
    best_start = distance.min(axis=0) + assigned
    force_loss = (best_start[:, None] - weight).min(axis=0)
    credit = -np.maximum(force_loss, 0)
    real = pick < n
    credit[pick[real]] = np.maximum(drop[real], 0)
    return credit


def verify():
    rng = np.random.default_rng(421666)
    cases = 0
    for h in range(1, 8):
        for n in range(1, 10):
            for _ in range(4):
                a = rng.integers(0, 8, size=(h, n)).astype(float)
                pred = assignment_credit(a)
                p = np.pad(a, ((0, 0), (0, h)))
                for j in range(n):
                    without = np.delete(p, j, axis=1)
                    skip = without[linear_sum_assignment(without, maximize=True)].sum()
                    force = p.copy()
                    force[:, j] += 1000
                    sel = linear_sum_assignment(force, maximize=True)
                    assert j in sel[1]
                    np.testing.assert_allclose(pred[j], p[sel].sum() - skip, atol=1e-10)
                    cases += 1
    return cases


NAMES = ['max_affinity', 'mean_affinity', 'independent_credit', 'independent_deficit',
         'assignment_credit', 'assignment_deficit', 'shuffled_credit', 'shuffled_deficit']


def features(sim, valid, cat, hcat, age, rng):
    n = len(cat)
    ans = np.zeros((n, len(NAMES)), 'f4')
    for k in np.intersect1d(cat[cat >= 0], hcat[hcat >= 0]):
        cols = np.flatnonzero(cat == k)
        hs = np.flatnonzero(hcat == k)
        matrix = sim[np.ix_(cols, hs)].T
        ok = valid[np.ix_(cols, hs)].T
        # A history slot may remain unmatched. Scale keeps recent actions more influential.
        utility = np.maximum(matrix.astype(float) - .45, 0) * ok
        time_weight = 1 / np.sqrt(1 + age[hs] / 8.)
        w = utility * time_weight[:, None]
        ans[cols, 0] = w.max(axis=0)
        ans[cols, 1] = w.mean(axis=0)
        # Unlimited listing capacity. Each event independently takes its best available offer.
        tops = w.argmax(axis=1)
        row = np.arange(len(hs))
        best = w[row, tops]
        runner = np.partition(w, -2, axis=1)[:, -2] if len(cols) > 1 else np.zeros(len(hs))
        np.add.at(ans[:, 2], cols[tops], best - runner)
        ans[cols, 3] = (best[:, None] - w).min(axis=0)
        credit = assignment_credit(w)
        ans[cols, 4] = np.maximum(credit, 0)
        ans[cols, 5] = np.maximum(-credit, 0)

        # Shuffle only valid slots within each candidate, category and history age band.
        # Missing cells, the candidate's set of affinities and the number of offers are fixed.
        swapped = utility.copy()
        bands = np.searchsorted([8, 16], age[hs], side='right')
        for band in np.unique(bands):
            ids = np.flatnonzero(bands == band)
            if len(ids) < 2:
                continue
            rank = np.argsort(np.where(ok[ids], rng.random((len(ids), len(cols))), np.inf), axis=0, kind='stable')
            dest = np.argsort(~ok[ids], axis=0, kind='stable')
            swapped[ids[dest], np.arange(len(cols))[None, :]] = np.take_along_axis(utility[ids], rank, axis=0)
        sham = assignment_credit(swapped * time_weight[:, None])
        ans[cols, 6] = np.maximum(sham, 0)
        ans[cols, 7] = np.maximum(-sham, 0)
    return ans
