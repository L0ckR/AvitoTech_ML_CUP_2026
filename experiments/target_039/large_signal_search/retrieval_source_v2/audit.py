"""Rebuild category and f2-group measurements, including excluded groups, on raw feeds."""

import json
import numpy as np
import polars as pl
from scipy import sparse

from .stage import CHOICE, GROUPS, HERE, NG_CAT, RAW_VAL, ROSTER, WORK


def main():
    with np.load(GROUPS / "refined.npz") as reference:
        ids, group, confidence = (reference[k] for k in ["ids", "group", "confidence"])
    keep = (group > 0) & (confidence >= 0.6)
    ids = ids[keep]
    _, compact = np.unique(group[keep], return_inverse=True)
    order = np.argsort(ids)
    ids = ids[order]
    compact = compact[order] + 1
    rng = np.random.default_rng(202603)
    reports = {}
    for split in ["train", "val"]:
        with np.load(CHOICE / (split + ".npz")) as z:
            feed = z["feed"]
        values = sparse.load_npz(WORK / (split + "-measure.npz"))
        counts = sparse.load_npz(WORK / (split + "-count.npz"))
        files = (
            sorted(json.loads(ROSTER.read_text()).values())
            if split == "train"
            else sorted((RAW_VAL / "impressions").glob("*.parquet"))
        )
        tested = candidates = fields = 0
        for j in rng.choice(len(files), 4, replace=False):
            d = pl.read_parquet(
                files[j], columns=["feed_id", "f3", "f2", "category_id", "item_id"]
            )
            rows = rng.permutation(len(d))
            batch = 0
            for r in rows:
                row = d.row(int(r), named=True)
                fr = int(np.searchsorted(feed, row["feed_id"]))
                if fr == len(feed) or feed[fr] != row["feed_id"]:
                    continue
                it = np.asarray(row["item_id"])
                loc = np.searchsorted(ids, it).clip(max=len(ids) - 1)
                known = ids[loc] == it
                cat = np.asarray(row["category_id"])
                cs = np.r_[cat, compact[loc[known]] + NG_CAT]
                m = np.r_[row["f3"], np.asarray(row["f2"])[known]]
                uniq, inv, n = np.unique(cs, return_inverse=True, return_counts=True)
                act = values[fr].indices
                np.testing.assert_array_equal(uniq, act)
                np.testing.assert_array_equal(n, counts[fr].data)
                np.testing.assert_allclose(
                    np.bincount(inv, weights=m) / n, values[fr].data, atol=3e-6, rtol=0
                )
                tested += 1
                candidates += len(it)
                fields += len(n)
                batch += 1
                if batch == 25:
                    break
        reports[split] = dict(
            feeds=tested, candidates=candidates, group_measurements=fields
        )
    (HERE / "raw-audit.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(reports)


if __name__ == "__main__":
    main()
