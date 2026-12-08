"""Locate two equal-distance, same-category negatives around a witnessed first hit."""

import json
from pathlib import Path
import numpy as np

from ..roster import WORK as SRC, load_shard

HERE = Path(__file__).resolve().parent
WORK = SRC / "prefix-risk"


def save(k, v):
    (HERE / (k + ".json")).write_text(
        json.dumps(v, indent=2, allow_nan=False, default=lambda n: n.item()) + "\n"
    )


def main():
    WORK.mkdir(exist_ok=True)
    r = dict(np.load(SRC / "roster.npz"))
    offsets = np.r_[0, np.cumsum(r["size"], dtype="i8")]
    data = []
    for part in range(512):
        rows = np.flatnonzero(r["part"] == part)
        if not len(rows):
            continue
        off, pos, cat, y, ids = load_shard(
            part, ("offset", "pos", "cat", "target", "iid")
        )
        for j in rows:
            g = r["menu"][j]
            start, end = off[g : g + 2]
            p, c, t = pos[start:end], cat[start:end], y[start:end]
            first = r["first"][j]
            pivot = p[first]
            order = np.argsort(p, kind="stable")
            levels = p[order]
            if (
                levels[0] == pivot
                or levels[-1] == pivot
                or np.any(np.diff(levels) == 0)
            ):
                continue
            upper = np.flatnonzero((p < pivot) & (t == 0))
            if not len(upper):
                continue
            reflection = 2 * pivot - p[upper]
            loc = np.searchsorted(levels, reflection).clip(max=len(p) - 1)
            lower = order[loc]
            keep = (
                (p[lower] == reflection)
                & (t[lower] == 0)
                & (c[lower] == c[upper])
                & (ids[start + lower] != ids[start + upper])
            )
            if not keep.any():
                continue
            up, down = upper[keep], lower[keep]
            next_hits = p[(t > 0) & (p > pivot)]
            multi = r["count"][j] > 1
            if multi:
                if not len(next_hits):
                    continue
                reached = p[down] < next_hits.min()
                up, down = up[reached], down[reached]
                if not len(up):
                    continue
            k = np.lexsort((-p[up], c[up] != c[first]))[0]
            upper_slot, lower_slot = up[k], down[k]
            closest = int(np.argmax(p[up]))
            assert (
                p[first] - p[upper_slot] == p[lower_slot] - p[first] > 0
                and t[first] == 1
                and c[upper_slot] == c[lower_slot]
            )
            data.append(
                (
                    j,
                    offsets[j] + first,
                    offsets[j] + upper_slot,
                    offsets[j] + lower_slot,
                    p[first] - p[upper_slot],
                    c[upper_slot] == c[first],
                    multi,
                    r["split"][j],
                    r["uid"][j],
                    offsets[j] + up[closest],
                    offsets[j] + down[closest],
                )
            )
    a = np.asarray(data, dtype="i8")
    report = {}
    for tag, split in (("fit", 1), ("hold", 2)):
        for label, multi in (("single", 0), ("both_reached", 1)):
            s = a[(a[:, 6] == multi) & (a[:, 7] == split)]
            assert len(np.unique(s[:, 8])) == len(s)
            report[tag + "_" + label] = dict(
                buyers=len(s),
                all_three_same_category=int(s[:, 5].sum()),
                median_distance=float(np.median(s[:, 4])),
            )
    assert not np.intersect1d(a[a[:, 7] == 1, 8], a[a[:, 7] == 2, 8]).size
    np.save(WORK / "rows.npy", a)
    save("support", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
