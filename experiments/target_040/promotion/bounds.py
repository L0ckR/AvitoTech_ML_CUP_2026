"""Lower bounds on the full NDCG change when promoting one candidate in a saved ranking."""
from functools import lru_cache
from itertools import combinations

import numpy as np


DISCOUNT = 1./np.log2(np.arange(300)+2)
IDEAL = np.r_[0.,np.cumsum(DISCOUNT)]
CAPS = (2,5,10,300)
TOL = 3e-11


@lru_cache(maxsize=300)
def pair_sums(size):
    left, right = np.triu_indices(size,k=1)
    sums = DISCOUNT[left]+DISCOUNT[right]
    order = np.argsort(sums)
    return sums[order],left[order],right[order]


def layouts(size, positives, total):
    """All compatible binary positive-rank patterns up to four positives, in zero-based ranks."""
    disc = DISCOUNT[:size]
    if positives == 1:
        return [(int(i),) for i in np.flatnonzero(np.abs(disc-total) <= TOL)]
    sums, left, right = pair_sums(size)
    if positives == 2:
        lo, hi = np.searchsorted(sums,[total-TOL,total+TOL])
        return list(zip(left[lo:hi],right[lo:hi],strict=True))
    if positives == 3:
        need = total-disc
        low, high = np.searchsorted(sums,need-TOL),np.searchsorted(sums,need+TOL,side="right")
        return [(i,int(left[j]),int(right[j])) for i in np.flatnonzero(high>low)
                for j in range(low[i],high[i]) if left[j]>i]
    if positives == 4:
        need = total-sums
        low, high = np.searchsorted(sums,need-TOL),np.searchsorted(sums,need+TOL,side="right")
        return [(int(left[i]),int(right[i]),int(left[j]),int(right[j])) for i in np.flatnonzero(high>low)
                for j in range(low[i],high[i]) if left[j]>right[i]]
    return []


def from_layout(size, ranks):
    """Minimise separately for a known positive or negative proposed item, allowing all equal-score groups."""
    selected = np.zeros(size,bool)
    selected[list(ranks)] = True
    gap = np.r_[DISCOUNT[:size-1]-DISCOUNT[1:size],0.]
    lost = np.r_[0.,np.cumsum(selected*gap)[:-1]]
    out = np.zeros((2,len(CAPS)))
    for j, cap in enumerate(CAPS):
        limit = min(cap,size)
        possible_neg = np.flatnonzero(~selected[:limit])
        if len(possible_neg):
            out[0,j] = -lost[possible_neg[-1]]
        # The bottom of a tie group ending in a positive also has a positive label.
        # If every positive is within the cap, so is the bottom of its tie group.
        if ranks[-1] < limit:
            out[1,j] = 1.-DISCOUNT[ranks[0]]
    return out/IDEAL[len(ranks)]


@lru_cache(maxsize=45000)
def lower_bound(size, positives, ndcg):
    if positives==0 or positives==size:
        return np.zeros((2,len(CAPS))), "constant"
    total = float(ndcg)*IDEAL[positives]
    if not IDEAL[size]-IDEAL[size-positives]-TOL <= total <= IDEAL[positives]+TOL:
        raise ValueError("Archived metric is incompatible with the label count")
    if positives <= 4:
        compatible = layouts(size,positives,total)
        if not compatible:
            raise ValueError("No binary ranking matches the archived NDCG")
        lower = np.minimum.reduce([from_layout(size, p) for p in compatible])
        return lower, "enumerated"
    # With many clicks, relax their locations. The earliest feasible positive
    # must fit alongside the weakest possible other positives under this DCG.
    other_min = IDEAL[size]-IDEAL[size-positives+1]
    earliest = np.flatnonzero(DISCOUNT[:size-positives+1]+other_min <= total+TOL)[0]
    out = np.zeros((2,len(CAPS)))
    for j, cap in enumerate(CAPS):
        end = min(cap-1,size-1,earliest+positives)
        if end>earliest:
            out[0,j] = -(DISCOUNT[earliest]-DISCOUNT[end])/IDEAL[positives]
        if cap>=size:
            out[1,j] = (1.-DISCOUNT[earliest])/IDEAL[positives]
    return out, "relaxed"


def verify():
    # Enumerate every binary slate up to M=8, every candidate, and tied/strict score patterns.
    tested = 0
    for m in range(2,9):
        for k in range(1,m+1):
            for ranks in combinations(range(m),k):
                y = np.zeros(m,"i1")
                y[list(ranks)] = 1
                for width in (1,2,4,m):
                    scores = -(np.arange(m)//width).astype("f4")
                    ranking = np.lexsort((y,-scores))
                    base = float(y[ranking]@DISCOUNT[:m]/IDEAL[k])
                    bounds, _ = lower_bound(m,k,base)
                    for q in range(m):
                        modified = scores.copy()
                        modified[q] = scores.max()+1.
                        revised = y[np.lexsort((y,-modified))]@DISCOUNT[:m]/IDEAL[k]
                        for j, cap in enumerate(CAPS):
                            actual = revised-base if (scores>=scores[q]).sum()<=cap else 0.
                            if actual+1e-12 < bounds[y[q],j]:
                                raise AssertionError((m,k,ranks,width,q,cap,actual,bounds[y[q],j]))
                            tested += 1
    return tested


if __name__=="__main__":
    print("Exhaustive promotions checked:",verify())
