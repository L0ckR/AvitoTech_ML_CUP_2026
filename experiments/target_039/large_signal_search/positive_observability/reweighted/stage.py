"""Gather complete chronological menus; match the placebo within each actual slate."""

import json
import os
from pathlib import Path

import numpy as np

from ...input_information.sequence_negatives.choice_pilot.data import (
    NF,
    Shard,
    get_features,
    parts,
    vectors,
)

HERE = Path(__file__).resolve().parent
SOURCE = Path("/tmp/avito-positive-observability")
WORK = Path("/tmp/avito-positive-observability-reweighted")
MODE = os.environ.get("AVITO_OBS_REWEIGHT_MODE", "strict")
if MODE == "anchor16":
    SOURCE = SOURCE / "anchor16"
    WORK = WORK / "anchor16"
elif MODE != "strict":
    raise ValueError(MODE)
CUT = 1789603200


def dump(name, obj):
    (HERE / ((name if MODE == "strict" else MODE + "-" + name) + ".json")).write_text(
        json.dumps(obj, indent=2) + "\n"
    )


def metadata():
    splits = {"fit": [], "hold": []}
    official = np.unique(
        np.concatenate(
            [Shard(tag, p).uid for tag in ("val", "test") for p in parts(tag)]
        )
    )
    for p in parts("train"):
        shard = Shard("train", p)
        ctx = np.load(SOURCE / f"{p:03}/context.npy", mmap_mode="r")
        state = np.load(SOURCE / f"{p:03}/status.npy", mmap_mode="r")
        mixed = np.logical_or.reduceat(
            state == 1, shard.offset[:-1]
        ) & np.logical_or.reduceat(state == 2, shard.offset[:-1])
        for j, key in enumerate(splits, 1):
            ix = np.flatnonzero((ctx[:, 6] == 1) & (ctx[:, 7] == j))
            assert not np.any(np.isin(shard.uid[ix], official)) and np.all(
                shard.uid[ix] > 0
            )
            assert np.all(shard.timestamp[ix] < ctx[ix, 2])
            assert (
                (ctx[ix, 2] < CUT).all()
                if key == "fit"
                else (shard.timestamp[ix] >= CUT).all()
            )
            splits[key].append(
                np.column_stack(
                    [
                        np.full(len(ix), p),
                        ix,
                        shard.size[ix],
                        shard.uid[ix],
                        shard.feed[ix],
                        shard.timestamp[ix],
                        ctx[ix, 2],
                        mixed[ix],
                    ]
                )
            )
    out = {k: np.concatenate(v).astype("i4") for k, v in splits.items()}
    if MODE == "anchor16":
        for k, n in [("fit", 30488), ("hold", 3055)]:
            rows = out[k]
            mixed = rows[:, 7] > 0
            rest = np.flatnonzero(~mixed)
            draw = np.random.default_rng(410677 if k == "fit" else 410689)
            count = min(len(rest), n - int(mixed.sum()))
            assert count >= 0
            keep = np.sort(
                np.r_[np.flatnonzero(mixed), draw.choice(rest, count, replace=False)]
            )
            out[k] = rows[keep]
    assert not np.intersect1d(out["fit"][:, 3], out["hold"][:, 3]).size
    return out


def gather():
    assert (SOURCE / "manifest.json").exists()
    WORK.mkdir(exist_ok=True)
    sets = metadata()
    bank = vectors("train")
    report = {}
    for label, meta in sets.items():
        sizes = meta[:, 2]
        offset = np.r_[0, sizes.cumsum()]
        rows = int(offset[-1])
        x = np.lib.format.open_memmap(
            WORK / f"{label}-X.npy", mode="w+", dtype="f4", shape=(rows, NF)
        )
        cols = {
            k: np.empty(rows, dt)
            for k, dt in [
                ("cat", "i1"),
                ("pos", "i2"),
                ("cell", "i2"),
                ("edge", "i1"),
                ("status", "i1"),
                ("sham", "i1"),
                ("target", "i1"),
            ]
        }
        sums = {
            "mixed": 0,
            "changed_target_vs_normal": 0,
            "distinguishable_from_sham": 0,
            "rows_swapped": 0,
            "distinguished_eligible": 0,
            "all_feeds": len(meta),
            "candidates": rows,
            "unique_buyers": len(np.unique(meta[:, 3])),
        }
        for p in np.unique(meta[:, 0]):
            sh = Shard("train", p)
            state = np.load(SOURCE / f"{p:03}/status.npy", mmap_mode="r")
            for k in np.flatnonzero(meta[:, 0] == p):
                _, g, size, uid, feed, *_ = meta[k]
                src = slice(sh.offset[g], sh.offset[g + 1])
                dst = slice(offset[k], offset[k + 1])
                assert sh.feed[g] == feed and sh.uid[g] == uid
                v, _, cat = get_features(sh, g, np.arange(size), bank)
                x[dst] = v
                st = state[src]
                y = sh.target[src]
                assert (
                    np.array_equal(st > 0, y.astype(bool)) and st.max() <= 3 and y.any()
                )
                pos = sh.pos[src]
                last = pos.max()
                edge = pos == (last if last >= 30 else last - 2)
                # The published position is one-based; validate a special edge separately.
                # Define first-ten membership relative to the smallest released position.
                bins = np.where(edge, 2, (pos - pos.min() >= 10).astype(int))
                perm = st.copy()
                rng = np.random.default_rng([65027, int(feed)])
                eligible = False
                for b in range(3):
                    take = np.flatnonzero((bins == b) & ((st == 1) | (st == 2)))
                    if take.size:
                        eligible |= len(np.unique(st[take])) > 1
                        perm[take] = rng.permutation(st[take])
                mixed = np.any(st == 1) and np.any(st == 2)
                sums["mixed"] += int(mixed)
                sums["changed_target_vs_normal"] += int(len(np.unique(st[st > 0])) > 1)
                sums["distinguishable_from_sham"] += int(np.any(perm != st))
                sums["distinguished_eligible"] += int(eligible)
                sums["rows_swapped"] += int(np.sum(perm != st))
                for key, values in [
                    ("cat", cat),
                    ("pos", pos),
                    ("cell", sh.pos_cell[src]),
                    ("edge", edge),
                    ("status", st),
                    ("sham", perm),
                    ("target", y),
                ]:
                    cols[key][dst] = values
        x.flush()
        sums.update(
            positives=int(cols["target"].sum()),
            raw_counts=np.bincount(cols["status"], minlength=4).tolist(),
            changed_vs_normal_involving_ambiguous=sums["changed_target_vs_normal"]
            - sums["mixed"],
        )
        np.savez(WORK / f"{label}.npz", **cols, meta=meta, offset=offset)
        report[label] = sums
        print(label, sums, flush=True)
    dump("source", report)


if __name__ == "__main__":
    gather()
