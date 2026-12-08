"""Rebuild the archived handcrafted candidate-history controls on the frozen pool."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from experiments.target_039.action_trajectory.measure import candidate_features
from experiments.target_039.short_din_pilot.data import VAL, WINDOW, normalize


KEYS = ["feed_id", "item_id"]
SUMMARY = ("count", "mean_cosine", "max_cosine")
UNCONDITIONAL = ("any", "category", "recent8", "category_recent8", "repeat")
CONDITION = ("type1", "type_above1", "type_transition", "source_transition")
NAMES = [
    "category", "length", "query_vector_present",
    *(f"{subset}_{stat}" for subset in UNCONDITIONAL for stat in SUMMARY),
    *(f"{subset}_{kind}_{stat}" for subset in ("any", "category")
      for kind in CONDITION for stat in SUMMARY),
    *(f"query_vector_{i:02d}" for i in range(16)),
    *(f"{kind}_rate_{n}" for kind in ("type", "source") for n in (4, 16, WINDOW)),
    "category_type_rate",
]


def history_controls(query_cat, query_vec, items, cat, mark, source, hist_vec):
    general = candidate_features(query_cat, query_vec, items, cat, mark, source, hist_vec)
    freq = [
        (f[:n] > 1).sum() / max(1, (f[:n] > 0).sum())
        for f in (mark, source) for n in (4, 16, WINDOW)
    ]
    same = query_cat[:, None] == cat[None, :]
    category_rate = (same & (mark > 1)).sum(axis=1) / np.maximum((same & (mark > 0)).sum(axis=1), 1)
    return np.column_stack((general, query_vec[:, :16], np.tile(freq, (len(query_cat), 1)),
                            category_rate)).astype(np.float32)


def build(randomized, keys, val):
    with np.load(randomized) as file:
        r = {k: file[k] for k in file.files}
    lookup = pl.DataFrame({k: r[k] for k in KEYS}).with_row_index("idx")
    selected = pl.read_parquet(keys).sort(KEYS)
    joined = selected.join(lookup, on=KEYS, how="left", validate="1:1").sort(KEYS)
    if joined["idx"].null_count() or len(joined) != len(selected):
        raise ValueError("A frozen candidate is missing from the randomized data")
    idx = joined["idx"].to_numpy()
    # The compact Kaggle input intentionally omits history item IDs. Re-read them
    # locally to reproduce the archived repeat and action/source transition flags.
    raw_history = (
        pl.scan_parquet(sorted((val / "impressions").glob("*.parquet")))
        .filter(pl.col("item_id").list.len().is_between(5, 50))
        .select("feed_id", pl.col("history__item_id").list.head(WINDOW)).sort("feed_id").collect()
    )
    feed_ids = np.unique(r["feed_id"])
    np.testing.assert_array_equal(feed_ids, raw_history["feed_id"].to_numpy())
    np.testing.assert_array_equal(feed_ids[r["hidx"]], r["feed_id"])
    old_ids = raw_history["history__item_id"].to_list()
    controls = np.empty((len(idx), len(NAMES)), dtype=np.float32)
    context_ids = r["hidx"][idx]
    starting = np.r_[0, np.flatnonzero(context_ids[1:] != context_ids[:-1]) + 1]
    for start, end in zip(starting, np.r_[starting[1:], len(idx)]):
        h = context_ids[start]
        n = int(r["hlen"][h])
        history_items = np.asarray(old_ids[h], dtype=np.int64)
        if len(history_items) != n:
            raise ValueError("Randomized context differs from the original feed")
        rows = idx[start:end]
        controls[start:end] = history_controls(
            r["qcat"][rows], normalize(r["qvec"][rows]), history_items, r["hcat"][h, :n],
            r["htype"][h, :n], r["hsource"][h, :n], normalize(r["hvec"][h, :n]),
        )
    if not np.isfinite(controls).all():
        raise ValueError("Nonfinite common controls")
    return selected.hstack(pl.DataFrame(controls, schema=["hc_" + name for name in NAMES], orient="row"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--randomized", required=True, type=Path)
    parser.add_argument("--keys", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--val", type=Path, default=VAL)
    args = parser.parse_args()
    frame = build(args.randomized, args.keys, args.val)
    working = args.output.with_suffix(".partial")
    frame.write_parquet(working, compression="zstd")
    working.replace(args.output)
    with args.output.open("rb") as output:
        digest = hashlib.file_digest(output, "sha256").hexdigest()
    print(f"{len(frame)} candidates, {len(NAMES)} controls, sha256={digest}", flush=True)


if __name__ == "__main__":
    main()
