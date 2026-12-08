"""Recheck sampled audience pairs independently in original impression slates."""
import json
from collections import defaultdict

import numpy as np
import polars as pl

from .data import ACTIONS, DONOR_END, FILES, HERE, RAW, WORK
from ..shared_assortment.stage import half
from experiments.neural_fulltrain_20261117.compare import digest


def source_replay(graph):
    pick = pl.concat([graph.filter(pl.col("strict") == 0).sample(48, seed=1892),
                      graph.filter(pl.col("strict") == 1).sample(32, seed=1892)])
    terms = pl.concat([pick["item_id"], pick["alias"]]).unique().cast(pl.Int32)
    known = (pl.scan_parquet(str(RAW / "*.parquet")).select("user_id")
             .filter(pl.col("user_id") > 0).unique().collect()["user_id"])
    acts = pl.read_parquet(ACTIONS / "donors.parquet", columns=["user_id"])["user_id"]
    blocked = pl.concat([known, acts]).unique()
    key = terms.implode()
    cols = ["item_id", "category_id", "pos", "target"]
    source = (pl.scan_parquet(FILES).select("feed_id", "user_id", "timestamp", *cols)
              .filter((pl.col("timestamp") < DONOR_END) & (pl.col("user_id") > 0)
                      & ~pl.col("user_id").is_in(blocked.implode())
                      & pl.col("item_id").list.eval(pl.element().is_in(key)).list.any())
              .collect())
    # Use the complete original slate to derive the reach marker.
    source_events = {}
    records = 0
    term_set = set(terms.to_list())
    for fid, uid, ts, listing, cat, pos, y in source.iter_rows():
        assert ts < DONOR_END
        terminal = max((p for p, response in zip(pos, y) if response > 0), default=-1)
        for d, c, p in zip(listing, cat, pos):
            if d not in term_set or p < 0 or c < 0 or c > 63:
                continue
            event = source_events.setdefault((d, uid), [set(), set(), False, False])
            event[0].add(c)
            event[1].add(fid)
            event[2] |= p < 12
            event[3] |= p <= terminal
            records += 1
    bucket = defaultdict(dict)
    for (term, uid), row in source_events.items():
        if len(row[0]) == 1:
            bucket[term][uid] = row
    for row in pick.iter_rows(named=True):
        left, right = bucket[row["item_id"]], bucket[row["alias"]]
        same = [a for a in left.keys() & right.keys()
                if left[a][0] == right[a][0] == {row["category_id"]}]
        cross = [a for a in same if len(left[a][1] | right[a][1]) > 1]
        reaches = sum(left[a][3] and right[a][3] for a in same)
        assert row["degree"] == len(left)
        assert row["alias_degree"] == len(right)
        assert row["alias_head"] == sum(r[2] for r in right.values())
        assert row["alias_reached"] == sum(r[3] for r in right.values())
        assert (row["shared"], row["cross"], row["same_risk"]) == (len(same), len(cross), reaches)
        assert set(half(same)) == {0, 1}
        if row["strict"]:
            assert set(half(cross)) == {0, 1}
    return {"sampled_pairs": len(pick), "sampled_cross_slate_pairs": int(pick["strict"].sum()),
            "selected_listing_ids": len(terms), "source_rows_checked": records}


def main():
    path = WORK / "matched_aliases.parquet"
    pairs = pl.read_parquet(path)
    result = source_replay(pairs)
    result.update(matched_aliases_sha256=digest(path),
                  candidate_scores_input_sha256=digest(WORK / "coverage.parquet"))
    (HERE / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
