"""Compute the popularity-light exposure before each whole Moscow day with bounded memory."""
import fcntl
from pathlib import Path

import numba as nb
import numpy as np
from avito_ranker.data import flatten
from avito_ranker.features.exposure import CAP, cap_and_log

from neural_prepare import write_json
from ..full_graph.pool import digest


OUT = Path(".cache/target040/reference-inputs/exposure")


@nb.njit(cache=True)
def add_day(state, candidates, offsets, lengths, keep, first, last):
    for f in range(first, last):
        if keep[f]:
            for j in range(offsets[f], offsets[f] + lengths[f]):
                item = candidates[j]
                if state[item] < int(CAP):
                    state[item] += 1


def build():
    train = flatten.read_feeds("train")
    split_feeds = [flatten.read_feeds(s) for s in ("val", "test")]
    banned = np.unique(np.concatenate([f["user_id"].to_numpy() for f in split_feeds]))
    banned = banned[banned > 0]
    keep = ~np.isin(train["user_id"].to_numpy(), banned)
    items = {s:flatten.read_flat(s, "cand_item_id") for s in ("train", "val", "test")}
    state = np.zeros(1 + max(int(a.max()) for a in items.values()), "u1")
    if min(int(a.min()) for a in items.values()) < 0 or int(CAP) >= 255:
        raise ValueError("Invalid impression lookup")
    offsets, sizes, _, _ = flatten.feed_layout(train)
    days = flatten.moscow_day(train["timestamp"].to_numpy())
    boundaries = np.r_[0, np.flatnonzero(np.diff(days)) + 1, len(days)]
    if (np.diff(days) < 0).any() or days[-1] >= min(flatten.moscow_day(f["timestamp"].to_numpy()).min() for f in split_feeds):
        raise ValueError("Impression day overlaps evaluation")
    dst = OUT/"train.npy"
    tmp = dst.with_suffix(".partial")
    values = np.lib.format.open_memmap(tmp, mode="w+", dtype="u1", shape=items["train"].shape)
    selected = np.unique(items["train"][::max(1, len(items["train"])//24)])
    control = np.zeros(len(selected), "i8")
    records = []
    for first, last in zip(boundaries[:-1], boundaries[1:], strict=True):
        lo, hi = offsets[first], offsets[last-1] + sizes[last-1]
        np.testing.assert_array_equal(state[selected], np.minimum(control, CAP))
        values[lo:hi] = state[items["train"][lo:hi]]
        add_day(state, items["train"], offsets, sizes, keep, first, last)
        # Independent counts on a fixed sparse set of items, including repeated appearances.
        day_items = items["train"][lo:hi][np.repeat(keep[first:last], sizes[first:last])]
        matched = day_items[np.isin(day_items, selected, kind="sort")]
        control += np.bincount(np.searchsorted(selected, matched), minlength=len(selected))
        records.append(dict(day=int(days[first]), feeds=int(keep[first:last].sum()), rows=len(day_items)))
    values.flush()
    del values
    tmp.replace(dst)
    np.testing.assert_array_equal(state[selected], np.minimum(control, CAP))
    for split in ("val", "test"):
        path = OUT/(split+".npy")
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as file:
            np.save(file, state[items[split]], allow_pickle=False)
        tmp.replace(path)
    proof = dict(cap=int(CAP), rows={s:len(a) for s,a in items.items()}, days=records, excluded_users=len(banned),
                 final_known_items=int(np.count_nonzero(state)), direct_check_items=len(selected),
                 source="strictly earlier Moscow days; known evaluation buyers excluded from train impressions",
                 transform="stored uint8 count; upstream cap_and_log at model input",
                 sha256={s:digest(OUT/(s+".npy")) for s in items})
    if not np.array_equal(cap_and_log(np.arange(int(CAP)+1, dtype="f4")),
                          np.log1p(np.arange(int(CAP)+1, dtype="f4"))):
        raise ValueError("Exposure transform differs from the public recipe")
    write_json(OUT/"receipt.json", proof)
    write_json(Path(__file__).with_name("exposure.json"), proof)
    print(proof, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()
