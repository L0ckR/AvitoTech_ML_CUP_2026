"""Run the released per-feed context kernels on contiguous batches with restartable output."""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_feeds, read_flat, read_item_embeddings
from avito_ranker.features import feed_context as native
from avito_ranker.features.names import FEED_CONTEXT_INPUTS
from avito_ranker.paths import path


def compute(split, feeds, start, end):
    local = feeds.slice(start, end - start)
    c = int(local["cand_off"][0])
    h = int(local["hist_off"][0])
    nc = int(local["M"].sum())
    nh = int(local["H"].sum())
    frame = local.with_columns((pl.col("cand_off") - c).alias("cand_off"),
                               (pl.col("hist_off") - h).alias("hist_off"))
    def flat(_split, name, **_kwargs):
        if name == "user_emb":
            return read_flat(split, name)[start:end]
        if name.startswith("cand_"):
            return read_flat(split, name)[c:c+nc]
        if name.startswith("hist_"):
            return read_flat(split, name)[h:h+nh]
        raise KeyError(name)
    table = read_item_embeddings(split)
    with ExitStack() as stack:
        for key, value in (("read_feeds", lambda s: frame), ("read_flat", flat),
                           ("read_item_embeddings", lambda s: table), ("n_candidates", lambda s: nc)):
            stack.enter_context(patch.object(native, key, value))
        values = native.build_feed_context(split)
    assert set(values) == set(FEED_CONTEXT_INPUTS)
    return slice(c, c+nc), values


def verify():
    checked = {}
    for split in ("val", "test"):
        feats = path("data.feature_cache") / split
        feeds = read_feeds(split)
        windows = ((0, 256), (len(feeds)//2, len(feeds)//2+256), (len(feeds)-256, len(feeds)))
        count = 0
        for start, end in windows:
            span, values = compute(split, feeds, start, end)
            for key, value in values.items():
                expected = np.load(feats / (key + ".npy"), mmap_mode="r")[span]
                np.testing.assert_array_equal(expected, value)
            count += span.stop - span.start
        checked[split] = dict(feeds=3*256, candidates=count, columns=len(values))
    Path(__file__).with_name("context-check.json").write_text(json.dumps(checked, indent=2) + "\n")
    print("native parity", checked, flush=True)


def train():
    feeds = read_feeds("train")
    n = int(feeds["M"].sum())
    dest = path("data.feature_cache") / "train"
    scratch = dest / ".context"
    scratch.mkdir(parents=True, exist_ok=True)
    with (scratch / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = scratch / "progress.json"
        done = json.loads(progress.read_text()) if progress.exists() else dict(next_feed=0, rows=n)
        assert done["rows"] == n
        buffers = {}
        for key in FEED_CONTEXT_INPUTS:
            final = dest / (key + ".npy")
            tmp = scratch / (key + ".npy")
            if final.exists():
                if done["next_feed"] != len(feeds):
                    raise FileExistsError(final)
            else:
                if done["next_feed"] and not tmp.exists():
                    raise FileNotFoundError(tmp)
                buffers[key] = np.lib.format.open_memmap(tmp, mode="r+" if tmp.exists() else "w+",
                                                        shape=(n,), dtype="float32")
                assert buffers[key].shape == (n,) and buffers[key].dtype == np.float32
        for start in range(done["next_feed"], len(feeds), 32768):
            end = min(start+32768, len(feeds))
            span, values = compute("train", feeds, start, end)
            for key, value in values.items():
                buffers[key][span] = value
                buffers[key].flush()
            done["next_feed"] = end
            temporary = progress.with_suffix(".pending")
            temporary.write_text(json.dumps(done) + "\n")
            temporary.replace(progress)
            if not start or end % (32768*8) == 0 or end == len(feeds):
                print(f"{end:,}/{len(feeds):,} train feeds, {span.stop:,} candidates", flush=True)
        for key in buffers:
            (scratch / (key + ".npy")).replace(dest / (key + ".npy"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "train"])
    action = parser.parse_args().action
    verify()
    if action == "train":
        train()
