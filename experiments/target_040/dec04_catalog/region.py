"""Recover a persistent listing cluster from repeated equal nonzero f2 within individual past slates."""

import json
import argparse
import numba as nb
import numpy as np
from .catalog import OUT

NA = 3072


@nb.njit
def informative(x):
    x = x % 2.0
    return 0.025 < x < 0.970 and abs(64 * x - round(64 * x)) > 0.009


@nb.njit
def evidence(off, x, item, anchor, n):
    pos = np.zeros((NA, NA), "int32")
    neg = np.zeros((NA, NA), "int32")
    for f in range(n):
        low, hi = off[f], off[f + 1]
        rows = np.empty(hi - low, np.int64)
        k = 0
        for r in range(low, hi):
            if anchor[item[r]] >= 0 and informative(x[r]):
                rows[k] = r
                k += 1
        for j in range(k):
            a = rows[j]
            p = anchor[item[a]]
            for jj in range(j + 1, k):
                b = rows[jj]
                q = anchor[item[b]]
                if p == q:
                    continue
                l = min(p, q)
                h = max(p, q)
                if x[a] == x[b]:
                    pos[l, h] += 1
                else:
                    neg[l, h] += 1
    return pos, neg


def clusters(pos, neg):
    forbidden = (neg >= 2) & (neg > 8 * pos)
    forbidden |= forbidden.T
    reject = [set(np.flatnonzero(row)) for row in forbidden]
    members = [{i} for i in range(len(pos))]
    root = np.arange(len(pos))
    a, b = np.nonzero((pos >= 3) & (pos >= 10 * neg))
    strong = pos[a, b]
    merged = 0
    for j in np.argsort(-strong, kind="stable"):
        left, right = root[a[j]], root[b[j]]
        if left == right or not reject[left].isdisjoint(members[right]):
            continue
        if len(members[left]) < len(members[right]):
            left, right = right, left
        nodes = members[right]
        root[np.fromiter(nodes, int)] = left
        members[left].update(nodes)
        reject[left].update(reject[right])
        merged += 1
    _, labels = np.unique(root, return_inverse=True)
    return labels.astype("i4"), int(len(a)), int(merged)


@nb.njit
def propagate(off, x, item, source, n, verify, answer):
    # First pass obtains the Boyer-Moore majority candidate, second pass its exact votes.
    balance = np.zeros(len(source), "int32")
    count = np.zeros(len(source), "int32")
    for f in range(n):
        low, hi = off[f], off[f + 1]
        order = np.argsort(x[low:hi])
        i = 0
        while i < len(order):
            j = i + 1
            v = x[low + order[i]]
            while j < len(order) and x[low + order[j]] == v:
                j += 1
            if j - i >= 2 and informative(v):
                winner = -1
                tally = 0
                for a in range(i, j):
                    c = source[item[low + order[a]]]
                    if c < 0:
                        continue
                    if tally == 0:
                        winner = c
                        tally = 1
                    elif c == winner:
                        tally += 1
                    else:
                        tally -= 1
                agree = 0
                disagree = 0
                if winner >= 0:
                    for a in range(i, j):
                        c = source[item[low + order[a]]]
                        if c == winner:
                            agree += 1
                        elif c >= 0:
                            disagree += 1
                if agree >= 1 and agree >= 2 * disagree:
                    for a in range(i, j):
                        m = item[low + order[a]]
                        if source[m] >= 0:
                            continue
                        count[m] += 1
                        if verify:
                            if answer[m] == winner:
                                balance[m] += 1
                        elif balance[m] == 0:
                            answer[m] = winner
                            balance[m] = 1
                        elif answer[m] == winner:
                            balance[m] += 1
                        else:
                            balance[m] -= 1
            i = j
    return balance, count


@nb.njit
def verify_hold(off, x, item, labels, first):
    counts = np.zeros((2, 2), "int64")
    warm = 0
    total = 0
    for f in range(first, len(off) - 1):
        for r in range(off[f], off[f + 1]):
            if labels[item[r]] >= 0:
                warm += 1
            total += 1
            if not informative(x[r]) or labels[item[r]] < 0:
                continue
            # Fixed strides sample within a feed independently of property or class.
            for step in (1, 5, 17):
                q = r + step
                if (
                    q >= off[f + 1]
                    or not informative(x[q])
                    or labels[item[q]] < 0
                    or int(x[q] // 2) != int(x[r] // 2)
                ):
                    continue
                same = int(labels[item[q]] == labels[item[r]])
                exact = int(x[q] == x[r])
                counts[same, exact] += 1
    return counts, warm, total


def main(fine):
    key = np.load(OUT / "item-ids.npy", mmap_mode="r")
    item = np.load(OUT / "source-item.npy", mmap_mode="r")
    field = "f1" if fine else "f2"
    x = np.load(OUT / f"source-{field}.npy", mmap_mode="r")
    if fine:
        cat = np.load(OUT / "constants.npz")["native_cat"]
        x = x.astype("f8") + 2.0 * cat[item]
    off = np.load(OUT / "source-offsets.npy")
    stop = int(0.85 * (len(off) - 1))
    frequency = np.bincount(item[: off[stop]], minlength=len(key))
    rows = np.argpartition(frequency, -NA)[-NA:]
    anchor = np.full(len(key), -1, "i4")
    anchor[rows] = np.arange(NA)
    pos, neg = evidence(off, x, item, anchor, stop)
    labels, edges, joins = clusters(pos, neg)
    reliable = np.full(len(key), -1, "i4")
    reliable[rows] = labels
    stages = []
    for epoch in range(3):
        choice = np.full(len(key), -1, "i4")
        propagate(off, x, item, reliable, stop, False, choice)
        agree, votes = propagate(off, x, item, reliable, stop, True, choice)
        seed = (votes >= 2) & (agree >= 0.85 * votes)
        support = (votes >= 1) & (agree >= 0.72 * votes)
        current = reliable.copy()
        current[support] = choice[support]
        reliable[seed] = choice[seed]
        counts, warm, total = verify_hold(off, x, item, current, stop)
        stages.append(
            dict(
                pass_number=epoch + 1,
                seed_count=int((reliable >= 0).sum()),
                mapped_count=int((current >= 0).sum()),
                held_mapped_exposure_rate=warm / total,
                held_pair_counts=counts.tolist(),
                held_agree_within=float(counts[1, 1] / max(counts[1].sum(), 1)),
                held_agree_across=float(counts[0, 1] / max(counts[0].sum(), 1)),
            )
        )
        print("region", stages[-1], flush=True)
    # The final map is generated solely from the first 85% of the bounded source snapshots.
    np.save(OUT / ("fine-id.npy" if fine else "region-id.npy"), current)
    report = dict(
        anchor_items=NA,
        pair_edges=edges,
        merges=joins,
        anchor_clusters=int(labels.max() + 1),
        source_feeds=stop,
        held_train_feeds=len(off) - 1 - stop,
        stages=stages,
    )
    (OUT / ("fine.json" if fine else "regions.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--fine",
        action="store_true",
        help="Recover f1 contexts within each original category.",
    )
    main(p.parse_args().fine)
