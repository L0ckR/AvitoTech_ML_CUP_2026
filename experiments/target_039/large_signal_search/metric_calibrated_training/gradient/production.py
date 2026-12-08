"""Exact mass census on 512 production shards and final-stage readout gradient on four sampled shards."""

import json
import numpy as np
import polars as pl
from .run import HERE, CACHE, ANCHOR, kernel, components, rms, save
from ...sequential_transducer.data import ROOT, parts


def census():
    labels = []
    sizes = []
    sample = parts("train")
    assert len(sample) == 512
    for n in sample:
        root = ROOT / "train" / f"{n:03d}"
        y = np.load(root / "target.npy", mmap_mode="r")
        size = np.load(root / "size.npy")
        off = np.load(root / "offset.npy")[: len(size)]
        assert sum(size.astype("i8")) == len(y)
        k = np.add.reduceat(y, off, dtype="i8")
        labels.append(k)
        sizes.append(size)
    return np.concatenate(labels), np.concatenate(sizes)


def summary(k, n):
    ideal = np.r_[1.0, np.cumsum(1 / np.log2(2 + np.arange(k.max())))][k]
    w = k / ideal
    ok = k > 0

    def report(m):
        return dict(
            feeds=int(m.sum()),
            candidates=int(n[m].sum()),
            observed_positives=int(k[m].sum()),
            fraction_ListNet_feed_mass=float((ok & m).sum() / ok.sum()),
            fraction_k_IDCG_mass=float(w[m].sum() / w.sum()),
        )

    return dict(
        feeds=len(k),
        candidates=int(n.sum()),
        positives=int(k.sum()),
        maximum_positive_count=int(k.max()),
        by_positive_count={
            str(i): report(m) for i, m in [("0", k == 0), ("1", k == 1), ("2", k == 2), ("3+", k >= 3)]
        },
        by_length={
            i: report(m) for i, m in [("1-50", n <= 50), ("51-119", (n > 50) & (n < 120)), ("120+", n >= 120)]
        },
    )


def main():
    record = json.loads((ANCHOR.parent / "run.json").read_text())["pretraining"]
    k, n = census()
    allstats = summary(k, n)
    assert (len(k), int(n.sum())) == (record["feeds"], record["candidates"])
    doc = pl.concat([pl.read_parquet(CACHE / f"production-{i}.parquet") for i in range(4)]).sort(
        "feed_id", "pos", "item_id"
    )
    a, n = components(doc["feed_id"].to_numpy())
    starts = np.r_[a, len(doc)]
    y = doc["target"].to_numpy()
    pos = doc["pos"].to_numpy()
    size = np.repeat(n, n)
    k = np.add.reduceat(y, a)
    raw = doc["raw"].to_numpy().astype("f8")
    max_pos = np.repeat(np.maximum.reduceat(pos, a), n)
    np.testing.assert_array_equal(doc["max_pos"], max_pos)
    np.testing.assert_array_equal(doc["feed_size"], size)
    buckets = np.asarray(record["position_upper_bounds"])
    bias = np.array(record["position_bias"])
    score = raw + bias[np.searchsorted(buckets, pos, side="left")]
    sigma = 0.25 * rms(score, starts, np.ones(len(a), bool))
    assert doc["pos"].min() == 0
    gr = kernel(score, y, starts, doc["feed_id"].to_numpy()[a], sigma)

    def region(mask):
        return dict(
            rows=int(mask.sum()),
            positives=int(y[mask].sum()),
            positive_share=float(y[mask].sum() / y.sum()),
            listnet_abs_gradient_share=float(np.abs(gr[mask, 0]).sum() / np.abs(gr[:, 0]).sum()),
            expected_ndcg_abs_gradient_share=float(np.abs(gr[mask, 4]).sum() / np.abs(gr[:, 4]).sum()),
        )

    diag = dict(
        source=summary(k, n),
        sigma=sigma,
        bias=bias.tolist(),
        position_bounds=buckets.tolist(),
        shown_position_regions={
            key: region(m)
            for key, m in [
                ("first", pos == 0),
                ("first10", pos < 10),
                ("last_observed_pos", pos == max_pos),
                ("max_pos_minus_one", pos == max_pos - 1),
                ("max_pos_minus_two", pos == max_pos - 2),
            ]
        },
    )
    save(HERE / "production.json", dict(full=allstats, representative_four_shard_diagnostic=diag))
    print("PRODUCTION", allstats, diag["shown_position_regions"], flush=True)


if __name__ == "__main__":
    main()
