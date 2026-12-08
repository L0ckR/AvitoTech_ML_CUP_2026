"""Score reassigned neighbour identities against true older candidate occurrences."""

import numba as nb
import numpy as np


@nb.njit(parallel=True, cache=True)
def score_neighbors(
    feeds,
    co,
    n,
    ho,
    h,
    uid,
    ts,
    ci,
    hi,
    hpos,
    outoff,
    out,
    items,
    starts,
    lengths,
    owners,
    times,
    first,
    count,
    seq,
    pos,
):
    for j in nb.prange(len(feeds)):
        f = feeds[j]
        keys = np.full(1024, -1, np.int32)
        weight = np.zeros(1024, np.float32)
        for t in range(h[f]):
            x = hi[ho[f] + t]
            if x <= 0:
                continue
            k = (x * 2654435761) & 1023
            while keys[k] >= 0 and keys[k] != x:
                k = (k + 1) & 1023
            keys[k] = x
            weight[k] = max(weight[k], 0.95 ** hpos[ho[f] + t])
        for z in range(n[f]):
            row = outoff[j] + z
            a = ci[co[f] + z]
            affinity = 0.0
            if h[f] > 0 and a > 0 and a < len(first) and count[a] > 0:
                lo = first[a]
                end = lo + count[a]
                lower = lo
                upper = end
                while lower < upper:
                    mid = (lower + upper) // 2
                    if times[seq[mid]] < ts[f]:
                        lower = mid + 1
                    else:
                        upper = mid
                for e in range(max(lo, lower - 3000), lower):
                    donor = seq[e]
                    if uid[f] > 0 and uid[f] == owners[donor]:
                        continue
                    p = pos[e]
                    head = starts[donor]
                    for q in range(max(0, p - 20), min(lengths[donor], p + 21)):
                        # The original candidate occurrence is an endpoint, never a neighbour.
                        if q == p:
                            continue
                        x = items[head + q]
                        if x <= 0 or x == a:
                            continue
                        k = (x * 2654435761) & 1023
                        while keys[k] >= 0 and keys[k] != x:
                            k = (k + 1) & 1023
                        if keys[k] == x:
                            affinity += weight[k] / abs(q - p)
            out[row, 0] = affinity
            out[row, 2] = affinity / np.sqrt(1.0 + out[row, 1])
