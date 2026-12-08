"""Independently reread every candidate occurrence, raw numeric input and the latest history."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import numpy as np
import polars as pl

from .data import Shard, RAW
from .stage import inventory, X, HC, HERE


def verify(pair):
    split, (number, path) = pair
    d = Shard(split, number)
    raw = pl.read_parquet(path)
    origin = raw.select("feed_id", "user_id", "timestamp").to_numpy()
    np.testing.assert_array_equal(origin, np.column_stack([d.feed, d.uid, d.timestamp]))
    np.testing.assert_array_equal(
        np.diff(d.offset), raw["item_id"].list.len().to_numpy()
    )
    cand = dict(idx="item_id__embedding_idx", iid="item_id", cat="category_id")
    if split != "test":
        cand["target"] = "target"
    if split == "train":
        cand["pos"] = "pos"
    for member, col in cand.items():
        assert np.array_equal(getattr(d, member), raw[col].explode().to_numpy()), (
            path,
            col,
        )
    for j, k in enumerate(X):
        assert np.array_equal(d.x[:, j], raw[k].explode().to_numpy(), equal_nan=True)
    assert np.array_equal(d.user.ravel(), raw["user_embedding"].explode().to_numpy())
    true_len = np.minimum(128, raw["history__item_id"].list.len().to_numpy())
    assert np.array_equal(true_len, d.hlen)
    mask = np.arange(128)[None, :] < true_len[:, None]
    for name, col in HC.items():
        v = raw[col].list.head(128).filter(pl.Series(true_len > 0)).explode().to_numpy()
        assert np.array_equal(getattr(d, name)[mask], v)
    h = hashlib.sha256()
    for member in ["feed", "offset", "iid", "target", "pos"]:
        h.update(getattr(d, member).tobytes())
    return (split, number, len(d.feed), len(d.iid), int(d.hlen.sum()), h.hexdigest())


def main():
    results = {}
    for split in RAW:
        jobs = [(split, x) for x in sorted(inventory(split).items())]
        with ThreadPoolExecutor(3) as pool:
            sums = list(pool.map(verify, jobs))
        digest = hashlib.sha256("".join(s[5] for s in sums).encode()).hexdigest()
        results[split] = dict(
            shards=len(sums),
            verified_feeds=sum(s[2] for s in sums),
            all_occurrences=sum(s[3] for s in sums),
            inspected_history_events=sum(s[4] for s in sums),
            occurrence_key_target_position_digest=digest,
        )
        print(split, results[split], flush=True)
    (HERE / "data-replay.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
