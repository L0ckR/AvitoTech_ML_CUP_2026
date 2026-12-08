"""Estimate item click lift on detected exploration traffic and transfer it to LambdaMART."""
import argparse
import json
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl

from neural_prepare import write_json
from .. import validation
from ..fdx_pilot import blend
from ..full_graph.pool import digest, pair
from ..swing.measure import ndcg

CACHE = blend.CACHE
DEFAULT = CACHE / "fdx-transfer-dec02" / "exploration"
PROB = CACHE / "fdx16p20/artifacts/exploration/train_prandom.npz"
TEMPORAL = CACHE / "fdx-transfer-dec02/tree/tree-temporal-val.parquet"
WEIGHTS = (0., .05, .1, .2, .4)
KEYS = validation.KEYS


@nb.njit(cache=True)
def count_pass(starts, sizes, domain, fold, item, category, slot, f1, click, lookup, counts, probability, totals, collect):
    for i in range(len(starts)):
        d = domain[i]
        if d < 0:
            continue
        half = fold[i]
        n = sizes[i]
        start = starts[i]
        size_bin = int(n >= 20) + int(n >= 50) + int(n >= 100) + int(n >= 200)
        last = slot[start:start + n].max()
        for row in range(start, start + n):
            pos = slot[row]
            position_bin = (0 if pos == 0 else 1 if pos == 1 else 2 if pos < 5
                            else 3 if pos < 10 else 4 if pos < 30 else 5 if pos < 75
                            else 6 if pos < 150 else 7)
            if pos == last:
                position_bin = 8
            elif pos + 3 >= last:
                position_bin = 9
            a = f1[row]
            affinity_bin = min(9, max(0, int(a * 10))) if np.isfinite(a) else 10
            c = category[row]
            if c < 0 or c >= 64:
                raise ValueError("Unexpected category ID")
            cell = (((size_bin * 10 + position_bin) * 11 + affinity_bin) * 64 + c)
            if collect:
                idx = lookup[item[row]] if 0 <= item[row] < len(lookup) else -1
                if idx >= 0:
                    totals[0, d, idx] += 1
                    totals[1, d, idx] += click[row]
                    totals[2, d, idx] += probability[1-half, d, cell]
            else:
                counts[half, d, cell, 0] += 1
                counts[half, d, cell, 1] += click[row]


def item_priors(out):
    def flat(split, name):
        return np.load(blend.FLAT / split / f"{name}.npy", mmap_mode="r")
    train, val, test = [pl.read_parquet(blend.FLAT / s / "feeds.parquet") for s in ("train", "val", "test")]
    users = train["user_id"].to_numpy()
    excluded = np.union1d(val["user_id"], test["user_id"])
    if train["timestamp"].max() >= min(val["timestamp"].min(), test["timestamp"].min()):
        raise ValueError("Training impressions must precede evaluation")
    sizes = train["M"].to_numpy()
    with np.load(PROB) as source:
        np.testing.assert_array_equal(source["fidx"], train["fidx"].to_numpy())
        random = (source["p_random"] > .9) & (sizes >= 50)
    domain = random.astype(np.int8)
    domain[np.isin(users, excluded[excluded > 0])] = -1
    # Keep every named buyer on one side of the cross-fitted expectation model.
    fold = (np.where(users > 0, users.astype("i8"), -1-train["feed_id"].to_numpy().astype("i8")) % 2).astype("i1")
    ids = np.union1d(flat("val", "cand_item_id"), flat("test", "cand_item_id"))
    lookup = np.full(int(ids[-1]) + 1, -1, np.int32)
    lookup[ids] = np.arange(len(ids), dtype=np.int32)
    inputs = [flat("train", "cand_" + k) for k in ("item_id", "category_id", "pos", "f1", "target")]
    counts = np.zeros((2, 2, 5*10*11*64, 2), dtype="i8")
    totals = np.zeros((3, 2, len(ids)), dtype="f8")
    args = (train["cand_off"].to_numpy(), sizes, domain, fold, *inputs, lookup, counts)
    p = np.zeros(counts.shape[:-1])
    print("Counting clicks by traffic, slate size, slot, affinity and category", flush=True)
    count_pass(*args, p, totals, False)
    broad = counts.reshape(2, 2, -1, 64, 2).sum(axis=3, keepdims=True)
    mean = (broad[..., 1] + .02) / (broad[..., 0] + 1)
    raw = counts.reshape(2, 2, -1,64,2)
    p[:] = ((raw[..., 1] + 128*mean) / (raw[..., 0] + 128)).reshape(p.shape)
    print("Cross-fitting expected clicks by held-out training buyer", flush=True)
    count_pass(*args, p, totals, True)
    columns = {"item_id": ids}
    for d, name in enumerate(("other", "random")):
        shows, hits, expected = totals[:, d]
        columns[f"{name}_shows"] = shows.astype("i4")
        columns[name] = np.log((hits + 2) / (expected + 2)).astype("f4")
    path = out / "items.parquet"
    pl.DataFrame(columns).write_parquet(path)
    write_json(out / "counts.json", dict(
        random_feeds=int((domain == 1).sum()), random_rows=int(sizes[domain == 1].sum()),
        other_feeds=int((domain == 0).sum()), other_rows=int(sizes[domain == 0].sum()),
        excluded_known_buyers=len(excluded[excluded > 0]), items=len(ids),
        model="2 cross-fitted buyer folds. Category cells shrunk by 128 shows toward the parent. Item lift uses 2 prior clicks.",
        probability_sha256=digest(PROB), items_sha256=digest(path)))
    return path


def experiment(out, path, temporal):
    prior = pl.read_parquet(path)
    if digest(path) != json.loads((out / "counts.json").read_text())["items_sha256"]:
        raise ValueError("Click prior digest mismatch")
    labels = validation.read_labels(CACHE / "raw/competition")
    users = pl.read_parquet(blend.FLAT / "val/feeds.parquet", columns=["feed_id", "user_id"])
    control = pl.read_parquet(temporal, columns=[*KEYS, "control"])
    held = (labels.filter(pl.col("timestamp") > validation.FIT_END)
            .with_columns(pl.col(KEYS).cast(pl.Int32)).join(control, on=KEYS, validate="1:1", how="left")
            .join(users, on="feed_id", validate="m:1", how="left")
            .join(prior, on="item_id", validate="m:1", how="left").sort(KEYS))
    if held.null_count().to_numpy().any() or held.height != control.height:
        raise ValueError("Incomplete held features or labels")
    f, y, base, user, ts = (held[c].to_numpy() for c in ("feed_id", "target", "control", "user_id", "timestamp"))
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    early = ts[starts] <= validation.TUNE_END
    if (early.sum(), (~early).sum()) != (2069,4811):
        raise ValueError("Unexpected future slates")
    waves = dict(early=early, late=~early, held=np.ones(len(starts), bool))
    original = ndcg(f, y, base)
    trials = {}
    keyed = held.select(KEYS).with_columns(held["control"])
    chosen = None
    for name in ("random", "other"):
        signal = held[name].to_numpy()
        variants = [ndcg(f, y, base + np.float32(w) * signal) for w in WEIGHTS]
        best = int(np.argmax([v[early].mean() for v in variants]))
        values = variants[best]
        trials[name] = dict(weight=WEIGHTS[best], early_grid=[float(v[early].mean()) for v in variants],
                            rows_with_prior=float((held[name + "_shows"] > 0).mean()), waves={})
        for wave, mask in waves.items():
            trials[name]["waves"][wave] = dict(
                control=float(original[mask].mean()), ndcg=float(values[mask].mean()),
                **pair(values[mask], original[mask], user[starts][mask], f[starts][mask]))
        if name == "random":
            chosen = WEIGHTS[best]
        keyed = keyed.with_columns(pl.Series(name, base + np.float32(WEIGHTS[best])*signal))
    keyed.write_parquet(out / "held.parquet")
    out_file = None
    if chosen:
        aligned = json.loads(blend.ALIGNMENT.read_text())["test"]
        _, _, keys = blend.load_split(blend.FLAT, "test", aligned)
        parent, _ = blend.load_scores(blend.PARENTS, blend.ANCHOR, "test", len(keys),
                                      expected_sha=aligned["models"][blend.ANCHOR]["aligned_sha256"])
        data = pl.DataFrame({"item_id": keys[:, 1]}).join(prior, on="item_id", how="left", validate="m:1", maintain_order="left")
        if data.null_count().to_numpy().any():
            raise ValueError("Missing test items")
        score = parent + np.float32(chosen) * data["random"].to_numpy()
        out_file = blend.serialize_submission(out / "submission.parquet", score, keys, blend.TEMPLATE)
    write_json(out / "prior-report.json", dict(weights=list(WEIGHTS), primary="random", trials=trials, submission=out_file))
    print(json.dumps(trials), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--temporal", type=Path, default=TEMPORAL)
    parser.add_argument("--reuse", action="store_true", help="Use the already verified prior table")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "items.parquet" if args.reuse else item_priors(args.output)
    experiment(args.output, path, args.temporal)


if __name__ == "__main__":
    main()
