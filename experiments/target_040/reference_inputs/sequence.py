"""Compute distance-weighted co-visits from strictly earlier train snapshots for a query panel."""
import argparse
import fcntl
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numba as nb
import numpy as np
from avito_ranker.data import flatten
from avito_ranker.features import covisitation as cv

from neural_prepare import write_json
from .blocks import BLOCK, ROOT, order


OUT = ROOT.parent / "sequence"


@nb.njit(cache=True)
def count_occurrences(sel, starts, sizes, items, lookup, counts):
    for seq in sel:
        start = starts[seq]
        for pos in range(sizes[seq]):
            item = items[start+pos]
            if 0 <= item < len(lookup):
                ix = lookup[item]
                if ix >= 0:
                    counts[ix] += 1


@nb.njit(cache=True)
def fill_occurrences(sel, starts, sizes, items, lookup, next_row, seqs, positions):
    for seq in sel:
        start = starts[seq]
        for pos in range(sizes[seq]):
            item = items[start+pos]
            if 0 <= item < len(lookup):
                ix = lookup[item]
                if ix >= 0:
                    row = next_row[ix]
                    seqs[row] = seq
                    positions[row] = pos
                    next_row[ix] += 1


def index(sel, queried, feeds):
    """Only the queried item IDs require posting lists. Each source history stays complete."""
    _, _, starts, sizes = flatten.feed_layout(feeds)
    items = flatten.read_flat("train", "hist_item_id")
    unique = np.unique(queried)
    if unique[0] < 0 or items.dtype != np.int32 or sizes.max() > 256:
        raise ValueError("Unexpected item or history encoding")
    lookup = np.full(int(unique[-1])+1, -1, "i4")
    lookup[unique] = np.arange(len(unique), dtype="i4")
    counts = np.zeros(len(unique), "i8")
    count_occurrences(sel, starts, sizes, items, lookup, counts)
    first = flatten.feed_offsets(counts)
    seqs = np.empty(counts.sum(), "i4")
    positions = np.empty(len(seqs), "i2")
    cursor = first.copy()
    fill_occurrences(sel, starts, sizes, items, lookup, cursor, seqs, positions)
    if not np.array_equal(cursor, first+counts):
        raise ValueError("Incomplete occurrence index")
    return SimpleNamespace(items=items, starts=starts, lengths=sizes, users=feeds["user_id"].to_numpy(),
                           times=feeds["timestamp"].to_numpy(), only_before=np.zeros(len(feeds), bool),
                           item_ids=unique, first=first, count=counts, occ_sequence=seqs, occ_position=positions)


class Queries:
    def __init__(self, split):
        self.split = split
        self.feeds = flatten.read_feeds(split)
        self.co, self.m, self.ho, self.h = flatten.feed_layout(self.feeds)
        self.cand = flatten.read_flat(split, "cand_item_id")
        self.items = flatten.read_flat(split, "hist_item_id")
        self.pos = flatten.read_flat(split, "hist_hpos")
        self.folder = OUT/split
        self.folder.mkdir(exist_ok=True, parents=True)

    def rows(self, block):
        lo = int(block)*BLOCK
        hi = min(lo+BLOCK, len(self.feeds))
        return np.arange(lo, hi, dtype="i8")

    def candidate_slice(self, feeds):
        lo, hi = feeds[0], feeds[-1]
        return slice(self.co[lo], self.co[hi]+self.m[hi])

    def score(self, idx, feeds):
        rows = self.candidate_slice(feeds)
        hs = slice(self.ho[feeds[0]], self.ho[feeds[-1]]+self.h[feeds[-1]])
        result = np.zeros((rows.stop-rows.start, 3), "f4")
        if idx is not None:
            cv._covisitation(np.arange(len(feeds), dtype="i8"), self.co[feeds]-rows.start,
                             self.m[feeds], self.ho[feeds]-hs.start, self.h[feeds],
                             self.feeds["user_id"].to_numpy()[feeds], self.feeds["timestamp"].to_numpy()[feeds],
                             self.cand[rows], self.items[hs], self.pos[hs], idx.items, idx.starts, idx.lengths,
                             idx.users, idx.times, idx.only_before, idx.item_ids, idx.first, idx.count,
                             idx.occ_sequence, idx.occ_position, result)
        if not np.isfinite(result).all() or (result < 0).any():
            raise ValueError("Invalid co-visitation values")
        return result

    def dst(self, block):
        return self.folder/f"{block:04d}.npy"


def source(day, train, excluded):
    selected = cv.source_feeds(before_day=day)
    return selected[~np.isin(train.feeds["user_id"].to_numpy()[selected], excluded)]


def atomic_array(dst, array):
    partial = dst.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    partial.replace(dst)


def run(action, panel):
    query = {s: Queries(s) for s in ("train", "val", "test")}
    train = query["train"]
    excluded = np.unique(np.concatenate([query[s].feeds["user_id"].to_numpy() for s in ("val","test")]))
    excluded = excluded[excluded > 0]
    days = flatten.moscow_day(train.feeds["timestamp"].to_numpy())
    tasks, blocks = {}, {}
    for split in (("train",) if action == "train" else ("val","test")):
        q = query[split]
        plan = order(len(q.feeds), split)[:panel if split == "train" else None]
        for block in plan:
            if q.dst(block).exists():
                continue
            rows = q.rows(block)
            parts = np.split(rows, np.flatnonzero(np.diff(days[rows]))+1) if split == "train" else [rows]
            blocks[split,int(block)] = np.zeros((q.m[rows].sum(), 3), "f4")
            for part in parts:
                day = int(days[part[0]]) if split == "train" else None
                tasks.setdefault(day, []).append((split,int(block),part))
    receipts = []
    for day, pieces in sorted(tasks.items(), key=lambda p: p[0] or 0):
        queried = np.concatenate([query[s].cand[query[s].candidate_slice(rows)] for s,_,rows in pieces])
        selected = source(day, train, excluded)
        if len(selected) and day is not None and days[selected].max() >= day:
            raise ValueError("Source snapshot reaches the query day")
        if len(selected) and day is None:
            latest = train.feeds["timestamp"].to_numpy()[selected].max()
            if latest >= min(query[s].feeds["timestamp"].min() for s in ("val","test")):
                raise ValueError("Training donors overlap evaluation timestamps")
        idx = index(selected, queried, train.feeds) if len(selected) else None
        n_occ = len(idx.occ_sequence) if idx is not None else 0
        print("index", day, len(selected), len(queried), n_occ, flush=True)
        for split, block, rows in pieces:
            q = query[split]
            first = q.co[int(block)*BLOCK]
            sl = q.candidate_slice(rows)
            blocks[split,block][sl.start-first:sl.stop-first] = q.score(idx, rows)
        receipts.append(dict(day=day, source_feeds=len(selected), postings=n_occ, query_rows=len(queried)))
        del idx
    for (split, block), values in blocks.items():
        atomic_array(query[split].dst(block), values)
    receipt = OUT/f"{action}-{panel}.json"
    if receipts:
        write_json(receipt, dict(names=list(cv.NAMES), rows_by_day=receipts, excluded_users=len(excluded),
                                 source="Latest eligible train snapshot per known buyer, all anonymous snapshots",
                                 upstream_kernel_sha=hashlib.sha256(Path(cv.__file__).read_bytes()).hexdigest()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("eval", "train"))
    parser.add_argument("--panel", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    nb.set_num_threads(args.threads)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/(args.action+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.action, args.panel)
