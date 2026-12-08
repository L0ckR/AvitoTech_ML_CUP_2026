"""Reconstruct the snapshot roster under the upstream lock and compare sampled tokens and targets."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.data.flatten import SPLITS, feed_offsets, read_feeds, read_flat
from avito_ranker.features.trajectory_encoder import corpus
from avito_ranker.features.trajectory_encoder.files import corpus_dir


def groups(name):
    if name == "all":
        selected = corpus.select_snapshots()
        return [(split, selected[split]) for split in SPLITS]
    start, end = corpus.window_bounds(int(name[-1]))
    feeds = read_feeds("train")
    before = feeds.filter(pl.col("timestamp") < start)
    inside = feeds.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") < end))
    submitted = np.load(corpus_dir(name) / "window_feeds.npy", mmap_mode="r")
    np.testing.assert_array_equal(submitted, np.sort(inside["fidx"].to_numpy()))
    selected = []
    for frame, pick in ((before, pl.col("fidx").last()), (inside, pl.col("fidx").first())):
        known = frame.filter(pl.col("user_id") != 0).sort(["timestamp", "fidx"]).group_by("user_id").agg(pick)
        anon = frame.filter(pl.col("user_id") == 0)
        selected.append(("train", np.sort(np.concatenate([known["fidx"].to_numpy(), anon["fidx"].to_numpy()]))))
    return selected


def audit(name):
    source = corpus_dir(name)
    def array(key):
        return np.load(source / (key + ".npy"), mmap_mode="r")
    off = array("seq_off")
    split_codes = array("seq_split")
    rng = np.random.default_rng(20261122)
    selected_rows = 0
    verified = []
    for code, (split, feed_ids) in enumerate(groups(name)):
        feeds = read_feeds(split)
        h = feeds["H"].to_numpy()[feed_ids]
        feed_ids = feed_ids[h > 0]
        h = h[h > 0].astype(np.int64)
        rows = slice(selected_rows, selected_rows + len(h))
        np.testing.assert_array_equal(np.diff(off[rows.start:rows.stop + 1]), h)
        np.testing.assert_equal((split_codes[rows] == code).all(), True)
        if name == "all":
            np.testing.assert_array_equal(array("seq_fidx")[rows], feed_ids)
        chosen = np.sort(rng.choice(len(h), min(len(h), 2048), replace=False))
        h = h[chosen]
        raw_off = feeds["hist_off"].to_numpy()[feed_ids[chosen]].astype(np.int64)
        offsets = feed_offsets(h)
        absolute = off[chosen + selected_rows]
        indices = np.repeat(absolute - offsets, h) + np.arange(h.sum())
        expected = {}
        for field, key in corpus.TOKEN_FIELDS.items():
            raw = read_flat(split, "hist_" + field)
            expected[field] = np.empty(int(h.sum()), raw.dtype)
            corpus.reverse_gather(raw_off, h, raw, offsets, expected[field])
            np.testing.assert_array_equal(expected[field], array(key)[indices])
        with_end = np.append(offsets, h.sum())
        tokens = [expected[k] for k in ("item_id", "event_type", "event_source")]
        fe = np.empty(len(indices), np.int32)
        new = np.empty_like(fe)
        multi = np.empty((len(indices), 4), np.int32)
        corpus.next_item_targets(with_end, *tokens, fe, new)
        corpus.next_feed_opens(with_end, *tokens, multi)
        for key, values in (("tgt_fe", fe), ("tgt_new", new), ("tgt_fe_multi", multi)):
            np.testing.assert_array_equal(values, array(key)[indices])
        verified.append(dict(split=split, label=code, sequences=len(feed_ids),
                             sampled_sequences=len(chosen), sampled_tokens=len(indices)))
        selected_rows = rows.stop
    assert len(off) == selected_rows + 1 and len(split_codes) == selected_rows
    n_tokens = int(off[-1])
    for key in (*corpus.TOKEN_FIELDS.values(), "tgt_fe", "tgt_new", "tgt_fe_multi"):
        assert len(array(key)) == n_tokens
    assert array("item_cnt").sum(dtype=np.int64) == n_tokens
    result = dict(name=name, sequences=selected_rows, tokens=n_tokens, groups=verified,
                  locked_polars=pl.__version__, locked_numpy=np.__version__)
    target = Path(__file__).with_name("corpus-" + name + "-check.json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["all", "window1", "window2", "window3"])
    audit(parser.parse_args().name)
