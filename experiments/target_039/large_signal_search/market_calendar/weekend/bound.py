"""Attainable full-NDCG delta bounds for two concrete total orders of one slate."""
from itertools import permutations

import numpy as np


def bounds_for_orders(before, after):
    """Return (minimum, maximum) over all nonempty assignments of binary relevance.

    Inputs contain the same unique item IDs, each ordered best to worst. Pass actual
    concrete orders: if raw scores tie and are resolved using the unknown target
    (negatives first), a target-independent ID tie break is not that metric.
    """
    before=np.asarray(before);after=np.asarray(after)
    if before.ndim!=1 or before.shape!=after.shape or not len(before):
        raise ValueError('Expected two nonempty one-dimensional orders of equal size')
    # Sorting IDs aligns per-candidate discount contributions for the two orders.
    r0=np.argsort(before,kind='stable');r1=np.argsort(after,kind='stable')
    sorted_ids=before[r0]
    if np.any(sorted_ids[1:]==sorted_ids[:-1]) or not np.array_equal(sorted_ids,after[r1]):
        raise ValueError('Both orders must contain exactly the same unique items')
    discount=1/np.log2(np.arange(len(before),dtype=float)+2)
    ideal=np.cumsum(discount)
    differences=np.sort(discount[r1]-discount[r0])
    # For a fixed positive count k, select k smallest or k largest discounts gained.
    lows=np.cumsum(differences)/ideal
    highs=np.cumsum(differences[::-1])/ideal
    # All candidates positive is admissible and gives zero exactly.
    return min(0.,float(np.min(lows))),max(0.,float(np.max(highs)))


def self_test():
    rng=np.random.default_rng(20783)
    checked=0;mask_count=0
    for n in range(1,8):
        canonical=np.arange(n)
        # Use noncontiguous IDs and a shuffled starting ranking.
        ids=rng.choice(10000,n,replace=False)
        before=rng.permutation(canonical)
        orders=permutations(canonical) if n<=5 else (rng.permutation(canonical) for _ in range(50))
        masks=((np.arange(1,2**n)[:,None]>>canonical)&1).astype(float)
        discount=1/np.log2(np.arange(n,dtype=float)+2)
        idcg=np.cumsum(discount)[masks.sum(1).astype(int)-1]
        base=(masks[:,before]@discount)/idcg
        for order in orders:
            order=np.asarray(order)
            delta=(masks[:,order]@discount)/idcg-base
            out=bounds_for_orders(ids[before],ids[order])
            np.testing.assert_allclose(out,(delta.min(),delta.max()),rtol=0,atol=3e-15)
            checked+=1;mask_count+=len(masks)
    for invalid in (([1,1],[1,1]),([1],[2]),([] ,[]),([1,2],[1])):
        try:
            bounds_for_orders(*invalid)
        except ValueError:
            continue
        raise AssertionError('Invalid candidate roster accepted')
    return {'distinct_order_comparisons':checked,'nonempty_label_assignments_checked':mask_count,
            'largest_exhaustive_binary_slate':7,'abs_tolerance':3e-15}


if __name__=='__main__':
    print(self_test())
