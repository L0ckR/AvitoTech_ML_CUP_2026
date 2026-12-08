"""Extract all candidates' pre-display category and group measurements for native choices."""

from pathlib import Path
import json

import numpy as np
import polars as pl
from scipy import sparse as sp

from ..choice_expert.data import WORK as CHOICE
from ..equality_groups.choice.fields import dictionary, lookup
from ..equality_groups.build import WORK as GROUPS
from ..market.graph import ROSTER, RAW_VAL

WORK = Path("/tmp/avito-other-fields")
HERE = Path(__file__).resolve().parent
NG_CAT = 128
CUTOFF = 1789603200


def main():
    code, groups = dictionary(GROUPS / "refined.npz")
    for split in ("train", "val"):
        path = CHOICE / (split + ".npz")
        with np.load(path) as z:
            feeds = z["feed"]
        assert np.all(np.diff(feeds) > 0)
        if split == "train":
            files = sorted(json.loads(ROSTER.read_text()).values())
        else:
            files = sorted((RAW_VAL / "impressions").glob("*.parquet"))
        buf = [[], [], [], []]
        for file in files:
            cols = ["category_id", "item_id", "f2", "f3"]
            d = pl.read_parquet(file, columns=["feed_id", *cols])
            ff = d["feed_id"].to_numpy()
            ix = np.searchsorted(feeds, ff).clip(max=len(feeds) - 1)
            use = feeds[ix] == ff
            d = (
                d.with_columns(pl.Series("r", ix.astype("i4")))
                .filter(pl.Series(use))
                .select("r", *cols)
                .explode(cols)
            )
            d = d.with_columns(
                pl.Series("entity", lookup(code, d["item_id"].to_numpy()))
            )

            def get(field, group, offset):
                x = d if field == "f3" else d.filter(pl.col("entity") > 0)
                x = x.group_by("r", group).agg(
                    pl.col(field).mean(), pl.len().alias("count")
                )
                buf[0].append(x["r"].to_numpy().astype("i4"))
                buf[1].append(x[group].to_numpy().astype("i4") + offset)
                buf[2].append(x[field].to_numpy().astype("f4"))
                buf[3].append(x["count"].to_numpy().astype("f4"))

            get("f3", "category_id", 0)
            get("f2", "entity", NG_CAT)
        r, g, v, c = (np.concatenate(s) for s in buf)
        for name, data in [("measure", v), ("count", c)]:
            a = sp.csr_matrix((data, (r, g)), shape=(len(feeds), NG_CAT + len(groups)))
            assert len(a.data) == len(data) and np.isfinite(a.data).all()
            sp.save_npz(WORK / (split + "-" + name + ".npz"), a)
        print(split, len(feeds), len(r), flush=True)


if __name__ == "__main__":
    main()
