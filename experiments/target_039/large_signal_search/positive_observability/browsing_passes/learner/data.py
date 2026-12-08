"""Pair all controls inside the very same menu and buyer, including a fixed event-slot permutation."""

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ....input_information.sequence_negatives.assess import hash64, pre_cut_buyers
from ....input_information.sequence_negatives.choice_pilot.data import (
    NF,
    Shard,
    get_features,
    parts,
    vectors,
)
from ...data.stage import WORK as SNAPSHOTS
from ..data.pairs import WORK as BANK

HERE = Path(__file__).resolve().parent
WORK = BANK / "learner"
ARMS = ("real", "sham", "witness", "ordinary")
CUT = 1789603200


def write(name, obj):
    (HERE / (name + ".json")).write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )


def table(sub):
    data = dict(np.load(BANK / (sub + "pairs.npz")))
    m = (
        (data["left_target"] == 1)
        & (data["right_target"] == 1)
        & (data["split"] > 0)
        & (data["left_event_slot"] - data["right_event_slot"] == 1)
        & (data["right_position"] - data["left_position"] >= 2)
    )
    x = np.column_stack(
        [
            data[k][m]
            for k in [
                "part",
                "menu",
                "feed",
                "uid",
                "t0",
                "gap",
                "split",
                "strict",
                "left_slot",
                "right_slot",
            ]
        ]
    )
    order = np.lexsort((x[:, 2], x[:, 0]))
    x = x[order]
    ptr = np.r_[0, np.flatnonzero(x[1:, 2] != x[:-1, 2]) + 1, len(x)]
    return {int(x[a, 2]): x[a:b] for a, b in itertools.pairwise(ptr)}


def pick(a, b, neg, allowed, pos, keys, feed):
    if not len(a):
        return None
    lo = np.minimum(pos[a], pos[b])
    hi = np.maximum(pos[a], pos[b])
    swapped = lo != pos[a]
    left = np.where(swapped, b, a)
    right = np.where(swapped, a, b)
    left_n = np.searchsorted(pos[neg], lo, side="right")
    right_n = np.searchsorted(pos[neg], hi, side="left")
    take = allowed[left] & allowed[right] & (left_n < right_n)
    if not np.any(take):
        return None
    ids = np.flatnonzero(take)
    loid = np.minimum(keys[left[ids]], keys[right[ids]]).astype("u8")
    hiid = np.maximum(keys[left[ids]], keys[right[ids]]).astype("u8")
    h = hash64(hash64(loid * np.uint64(2**32) + hiid) ^ np.uint64(feed))
    j = ids[np.argmin(h)]
    q = neg[left_n[j] : right_n[j]]
    # Resolve equally close choices independently of input item order and arm.
    err = abs(2 * pos[q].astype("i4") - lo[j] - hi[j])
    q = q[err == err.min()]
    q = q[np.argmin(hash64(keys[q].astype("u8") * np.uint64(2**32) + np.uint64(feed)))]
    return np.array([left[j], q, right[j]], "i4")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    real = table("")
    sham = table("sham-")
    common = sorted(set(real) & set(sham), key=lambda f: (real[f][0, 0], real[f][0, 1]))
    roster = np.load(SNAPSHOTS / "roster.npz")
    starts, lookup, succ = (roster[k] for k in ["starts", "look", "succ"])
    hist = np.load(SNAPSHOTS / "history-tokens.npy", mmap_mode="r")
    hlen = np.load(SNAPSHOTS / "history-length.npy", mmap_mode="r")
    occ = np.load(SNAPSHOTS / "recovered-zeros/occurrences.npy", mmap_mode="r")
    witness = occ[(occ[:, 7] == 1) & (occ[:, 16] > 0)]
    witness = witness[np.argsort(witness[:, 4], kind="stable")]
    wf = witness[:, 4]
    receipts = {}
    for split in (1, 2):
        receipts[split] = {
            "real_possible": sum(v[0, 6] == split for v in real.values()).item(),
            "sham_possible": sum(v[0, 6] == split for v in sham.values()).item(),
            "common_before_geometry": sum(
                real[f][0, 6] == split for f in common
            ).item(),
        }
    rows = []
    lastpart = -1
    for feed in common:
        r = real[feed]
        s = sham[feed]
        part, g, _, uid, _t0, _gap, split, _strict = r[0, :8]
        if part != lastpart:
            sh = Shard("train", part)
            lastpart = part
        ix = starts[part] + g
        old = lookup[ix]
        nxt = lookup[succ[ix]]
        assert old >= 0 and nxt >= 0 and sh.feed[g] == feed
        before = hist[old, : hlen[old]].astype("u4")
        after = hist[nxt, : hlen[nxt]].astype("u4")
        sl = slice(sh.offset[g], sh.offset[g + 1])
        key = sh.iid[sl]
        y = sh.target[sl]
        pos = sh.pos[sl].astype("i4")
        _ids, rev, count = np.unique(key, return_inverse=True, return_counts=True)
        allowed = (key > 0) & (count[rev] == 1) & (pos >= 2) & (pos <= pos.max() - 4)
        neg = np.flatnonzero(
            allowed & (y == 0) & ~np.isin(key, before) & ~np.isin(key, after)
        )
        if not len(neg):
            continue
        neg = neg[np.argsort(pos[neg], kind="stable")]
        w = witness[
            np.searchsorted(wf, feed) : np.searchsorted(wf, feed, side="right"), 2
        ]
        posix = np.flatnonzero(allowed & (y > 0))

        def allpairs(options):
            a, b = np.triu_indices(len(options), 1)
            return options[a], options[b]

        slots = []
        for a, b in [
            (r[:, 8], r[:, 9]),
            (s[:, 8], s[:, 9]),
            allpairs(w),
            allpairs(posix),
        ]:
            tri = pick(a, b, neg, allowed, pos, key, feed)
            if tri is None:
                break
            slots.append(tri)
        if len(slots) != 4:
            continue
        slots = np.stack(slots)
        assert np.all(y[slots] == np.array([1, 0, 1])) and np.all(
            np.diff(pos[slots], axis=1) > 0
        )
        rows.append(
            np.r_[
                r[0, :8],
                len(w),
                len(posix),
                len(pos),
                slots.ravel(),
                pos[slots].ravel(),
                sh.cat[sl][slots].ravel(),
            ]
        )
    raw = np.stack(rows).astype("i4")
    choose = np.lexsort((hash64(raw[:, 2].astype("u8") + np.uint64(843676)), raw[:, 3]))
    w = raw[choose]
    n = w[np.r_[True, np.diff(w[:, 3]) != 0]]
    n = n[np.argsort(n[:, 0], kind="stable")]
    uid = n[:, 3]
    split = n[:, 6]
    assert (
        not np.intersect1d(uid[split == 1], uid[split == 2]).size
        and not np.intersect1d(uid[split == 2], pre_cut_buyers()).size
    )
    assert not np.intersect1d(
        uid,
        np.concatenate([Shard(k, p).uid for k in ("val", "test") for p in parts(k)]),
    ).size
    assert (n[split == 1, 4] + n[split == 1, 5] < CUT).all() and (
        n[split == 2, 4] >= CUT
    ).all()
    slots = n[:, 11:23].reshape(-1, 4, 3)
    pos = n[:, 23:35].reshape(-1, 4, 3)
    cat = n[:, 35:47].reshape(-1, 4, 3)
    report = {"all": {}}
    for j in (1, 2):
        keep = split == j
        diff = (slots[:, 0] != slots[:, 1]).any(axis=1)
        counts = Counter()
        for arm in [1, 2, 3]:
            different = (slots[:, 0] != slots[:, arm]).any(axis=1)
            counts["different_" + ARMS[arm]] = int((keep & different).sum())
            counts["same_negative_" + ARMS[arm]] = int(
                (keep & (slots[:, 0, 1] == slots[:, arm, 1])).sum()
            )
        detail = {}
        for label, m in [
            ("two", keep & (n[:, 8] == 2)),
            ("three_plus", keep & (n[:, 8] >= 3)),
            ("all", keep),
            ("strict", keep & (n[:, 7] > 0)),
            ("strict_different", keep & (n[:, 7] > 0) & diff),
            ("different", keep & diff),
        ]:
            detail[label] = {
                "feeds": int(m.sum()),
                "actual_changed": int((m & diff).sum()),
                "old_equal_mid_samecat_gap16": {
                    arm: int(
                        (
                            np.all(cat[m, k, :] == cat[m, k, :1], axis=1)
                            & (pos[m, k, 0] + pos[m, k, 2] == 2 * pos[m, k, 1])
                            & (pos[m, k, 2] - pos[m, k, 0] <= 16)
                        ).sum()
                    )
                    for k, arm in enumerate(ARMS)
                },
                "avg_screen_width": {
                    arm: float((pos[m, k, 2] - pos[m, k, 0]).mean())
                    for k, arm in enumerate(ARMS)
                },
            }
        report["all"][j] = {
            **receipts[j],
            "common_after_geometry": int((raw[:, 6] == j).sum()),
            "one_per_buyer": int(keep.sum()),
            **counts,
            "strata": detail,
        }
    np.savez(WORK / "roster.npz", meta=n[:, :11], slots=slots, pos=pos, cat=cat)
    write("support", report)
    print("support", report["all"], flush=True)
    bank = vectors("train")
    xx = np.lib.format.open_memmap(
        WORK / "X.npy", mode="w+", dtype="f4", shape=(len(n), 4, 3, NF)
    )
    for p in np.unique(n[:, 0]):
        sh = Shard("train", p)
        for row in np.flatnonzero(n[:, 0] == p):
            unique, inverse = np.unique(slots[row].ravel(), return_inverse=True)
            v, _, c = get_features(sh, n[row, 1], unique, bank)
            xx[row] = v[inverse].reshape(4, 3, -1)
            np.testing.assert_array_equal(cat[row], c[inverse].reshape(4, 3))
    xx.flush()
    (WORK / "staged.txt").write_text("complete\n")


if __name__ == "__main__":
    main()
