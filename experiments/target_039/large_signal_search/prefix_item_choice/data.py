"""Recover the observed chronology for old sequences and for supervised slates."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from ..item_pair_towers.data import CUT, FILES, H, ROSTER
from ..market.graph import RAW_TRAIN, RAW_VAL, embeddings
from ..exact_covisits.release.features import TEST, VAL

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-prefix-item-choice")
SUP = Path("/tmp/avito-supervised-tower-choices")
WIDTH = 32
VEC_ROOT = {"train": RAW_TRAIN, "val": RAW_VAL, "test": TEST.parent}
BOOK = {"train": "/tmp/avito-revisit-duels/rq-train.npy", "val": "/tmp/avito-revisit-duels/rq-val.npy"}
SEED = 48019


def history(path, roster):
    raw = pl.scan_parquet(path).select("feed_id", *H)
    kept = raw.filter(pl.col("feed_id").is_in(roster.implode())).collect()
    feeds = kept["feed_id"].to_numpy()
    cols = [np.full((len(kept), WIDTH), -1, dt) for dt in ("i4", "i1", "i1", "i1")]
    # The last recorded action on a listing is the available input before moving to a new listing.
    kept = kept.with_row_index("g").filter(pl.col(H[0]).list.len() > 0)
    if len(kept):
        n = kept[H[0]].list.len().to_numpy()
        g = np.repeat(kept["g"].to_numpy(), n)
        item, idx, cat, kind, src = [kept[k].explode().to_numpy() for k in H]
        keep = (item > 0) & (idx >= 0)
        g, item, idx, cat, kind, src = (v[keep] for v in (g, item, idx, cat, kind, src))
        if len(g):
            distinct = np.r_[True, (g[1:] != g[:-1]) | (item[1:] != item[:-1])]
            g, idx, cat, kind, src = (v[distinct] for v in (g, idx, cat, kind, src))
            st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
            col = np.arange(len(g)) - np.repeat(st, np.diff(np.r_[st, len(g)]))
            within = col < WIDTH
            for dst, values in zip(cols, (idx, cat, kind, src)):
                dst[g[within], col[within]] = values[within]
    return feeds, cols


def build_histories(paths, groups):
    combined = np.concatenate(list(groups.values()))
    assert len(np.unique(combined)) == len(combined)
    keys = np.argsort(combined)
    sorted_ids = combined[keys]
    requests = pl.Series(sorted_ids)
    out = [np.full((len(combined), WIDTH), -1, dt) for dt in ("i4", "i1", "i1", "i1")]
    seen = np.zeros(len(combined), bool)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for feeds, cols in pool.map(lambda path: history(path, requests), paths):
            ix = keys[np.searchsorted(sorted_ids, feeds)]
            assert np.array_equal(combined[ix], feeds) and not seen[ix].any()
            seen[ix] = True
            for dst, vals in zip(out, cols):
                dst[ix] = vals
    assert seen.all()
    offset = 0
    for name, feed in groups.items():
        where = slice(offset, offset+len(feed))
        for arr, field in zip(out, ("idx", "cat", "type", "source")):
            np.save(WORK / f"{name}-{field}.npy", arr[where])
        offset += len(feed)


def main(split):
    WORK.mkdir(exist_ok=True)
    if split == "train":
        roster = pl.read_parquet(ROSTER / "roster.parquet").filter(pl.col("timestamp") <= CUT)
        selected = np.random.default_rng(SEED).choice(len(roster), 524288, replace=False)
        roster = roster[selected].sort("timestamp", "feed_id")
        source = {k: np.load(SUP/"source"/(k+".npy")) for k in ("feed","timestamp","uid")}
        assert roster["timestamp"].max() < source["timestamp"].min()
        assert not np.intersect1d(roster["user_id"], source["uid"]).size
        cut = int(np.quantile(roster["timestamp"], .94, method="lower"))
        fit = roster["timestamp"].to_numpy() < cut
        np.save(WORK/"organic-fit.npy", fit)
        np.save(WORK/"organic-feed.npy", roster["feed_id"].to_numpy())
        np.save(WORK/"organic-timestamp.npy", roster["timestamp"].to_numpy())
        build_histories(FILES, {"organic":roster["feed_id"].to_numpy(),"source":source["feed"]})
        report = dict(shards=len(FILES), organic=len(fit), fit=int(fit.sum()), hold=int((~fit).sum()),
                      latest_organic=int(roster["timestamp"].max()), earliest_choice=int(source["timestamp"].min()),
                      supervised_buyers=len(source["feed"]), cutoff=cut)
        (HERE/"inventory.json").write_text(json.dumps(report, indent=2)+"\n")
    else:
        fold = VAL if split == "val" else TEST
        feeds = pl.scan_parquet(str(fold/"*.parquet")).select("feed_id").sort("feed_id").collect()["feed_id"].to_numpy()
        if split == "val":
            assert np.array_equal(feeds, np.load(SUP/"val/feed.npy"))
        build_histories(sorted(fold.glob("*.parquet")), {split:feeds})
    print("histories ready", split, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("split", choices=["train","val","test"])
    main(arg.parse_args().split)
