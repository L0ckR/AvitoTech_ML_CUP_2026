"""Verify matched action order directly in the original pair of impression snapshots."""

import numpy as np
import polars as pl

from .source import PAIRS, WORK, save
from ...data.stage import HIST, WORK as OBS
from ...data.raw_replay import alignment
from ....sequential_transducer.stage import inventory


def main():
    p = dict(np.load(PAIRS / "pairs.npz"))
    files = inventory("train")
    roster = np.load(OBS / "roster.npz")
    rng = np.random.default_rng(93843)
    wanted = {}
    cases = []
    counts = {}
    for split in ("fit", "hold"):
        pair = np.load(WORK / (split + ".npz"))["pairs"]
        rows = pair[rng.choice(len(pair), 16, replace=False)].ravel()
        for j in rows:
            part, g = int(p["part"][j]), int(p["menu"][j])
            ctx = np.load(
                OBS / "anchor16" / f"{part:03d}" / "context.npy", mmap_mode="r"
            )[g]
            part2, g2 = map(int, ctx[:2])
            now, after = (
                int(p["feed"][j]),
                int(roster["f"][roster["starts"][part2] + g2]),
            )
            wanted.setdefault(part, set()).add(now)
            wanted.setdefault(part2, set()).add(after)
            cases.append((j, now, after))
        counts[split] = len(rows)
    lookup = {}
    columns = [
        "feed_id",
        "user_id",
        "timestamp",
        "item_id",
        "target",
        "category_id",
        "pos",
        *HIST,
    ]
    for part, ids in wanted.items():
        data = (
            pl.scan_parquet(files[part])
            .select(columns)
            .filter(
                pl.col("feed_id").is_in(
                    pl.Series(sorted(ids), dtype=pl.Int32).implode()
                )
            )
            .collect()
        )
        for doc in data.iter_rows(named=True):
            lookup[doc["feed_id"]] = doc
    for j, now, after in cases:
        a, b = lookup[now], lookup[after]
        assert (
            a["user_id"] == b["user_id"] == p["uid"][j]
            and a["timestamp"] < b["timestamp"]
        )
        old_seq = list(zip(*(a[col] for col in HIST)))
        seq = list(zip(*(b[col] for col in HIST)))
        status, added, _ = alignment(old_seq, seq, True)
        assert status == 1
        for role in ("left", "right"):
            item = p[role + "_item"][j]
            k = a["item_id"].index(item)
            assert a["target"][k] == 1 and a["pos"][k] == p[role + "_position"][j]
            hits = [i for i, e in enumerate(seq[:added]) if e[0] == item]
            assert hits == [p[role + "_event_slot"][j]]
            assert seq[hits[0]] == (
                item,
                a["category_id"][k],
                p[role + "_type"][j],
                p[role + "_source"][j],
            )
        assert p["left_event_slot"][j] - p["right_event_slot"][j] == 1
    save(
        "raw-replay",
        dict(
            pairs=counts,
            original_shards=len(wanted),
            snapshots=len(lookup),
            unique_items_and_adjacent_event_slots_verified=True,
        ),
    )


if __name__ == "__main__":
    main()
