"""Independently replay the sample schedule, averaged tensors and candidate output layout."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from .train import WORK, SEEDS, save
from ..earlier.common import digest as feed_digest
from ....r02_tuning.run import schedule
from ....target_guided_updates.evaluate import digest


def main():
    torch.set_num_threads(2)
    p = np.load(WORK / "roster.npz")
    raw = (
        pl.scan_parquet("/tmp/avito-model-plan/real_val/impressions/*.parquet")
        .select(
            "feed_id",
            "timestamp",
            "user_id",
            pl.col("item_id").list.len().alias("size"),
            pl.col("history__item_id").list.len().alias("hlen"),
        )
        .sort("timestamp", "feed_id")
        .collect()
    )
    u = raw["user_id"].to_numpy()
    f = raw["feed_id"].to_numpy()
    assert (
        np.array_equal(f, p["feed"])
        and np.array_equal(u, p["user"])
        and np.array_equal(raw["timestamp"], p["time"])
    )
    fit = p["fit"]
    hold = p["hold"]
    fold = p["fold"]
    H = raw["hlen"].to_numpy()
    N = raw["size"].to_numpy()
    d = SimpleNamespace(
        offsets=np.r_[0, N.cumsum(dtype="i8")], history_offsets=np.r_[0, H.cumsum(dtype="i8")]
    )
    info = {}
    for seed in SEEDS:
        receipt = json.loads((WORK / f"seed-{seed}.json").read_text())
        assert receipt["training_ids_sha256"] == feed_digest(f[fit]) and receipt[
            "hold_ids_sha256"
        ] == feed_digest(f[hold])
        out = {}
        for kind in ["bag", "full"]:
            states = []
            per_member = {}
            for k in range(3):
                expected = fit[fold != k] if kind == "bag" else fit
                schedule_seed = seed + 1009 * k
                plan = schedule(d, expected, 942 if kind == "full" and k == 0 else 314, seed=schedule_seed)
                labels = [(314, kind + str(k))] + (
                    [(471, "full2pass"), (942, "full_long")] if kind == "full" and k == 0 else []
                )
                for steps, arm in labels:
                    actual = plan[:steps].ravel()
                    rr = receipt["checkpoints"][f"seed-{seed}-{arm}"]
                    assert rr["order_sha256"] == feed_digest(f[actual])
                    assert len(np.unique(actual)) == rr["distinct"] == len(expected)
                    assert not np.intersect1d(actual, hold).size
                    _, counts = np.unique(actual, return_counts=True)
                    per_member[arm] = dict(
                        steps=steps,
                        visits=len(actual),
                        unique_feeds=len(counts),
                        visits_per_feed={
                            str(int(v)): int(c) for v, c in zip(*np.unique(counts, return_counts=True))
                        },
                    )
                states.append(
                    torch.load(WORK / f"seed-{seed}-{kind}{k}.pt", map_location="cpu", weights_only=True)
                )
            stored = torch.load(
                WORK / f"seed-{seed}-{kind}_weights.pt", map_location="cpu", weights_only=True
            )
            error = 0.0
            values = 0
            different = 0
            for key, expected in stored.items():
                samples = [st[key] for st in states]
                if expected.is_floating_point():
                    average = (samples[0].double() + samples[1].double() + samples[2].double()) / 3
                    diff = torch.abs(average.float() - expected)
                    error = max(error, float(torch.max(diff)))
                    different += int(torch.count_nonzero(diff))
                    values += expected.numel()
                else:
                    assert all(torch.equal(a, expected) for a in samples)
            assert error == 0
            out[kind] = dict(
                sample_schedule=per_member,
                average_weights_checked=values,
                max_abs_difference=error,
                different_values=different,
            )
        info[str(seed)] = out
    value = pl.read_parquet(WORK / "val-ensembles.parquet")
    assert value.height == 662210 and value["feed_id"].n_unique() == 6880
    assert value.select("feed_id", "item_id").equals(
        value.sort("feed_id", "item_id").select("feed_id", "item_id")
    )
    assert not value.select("feed_id", "item_id").is_duplicated().any()
    save(
        "audit",
        dict(
            seeds=info,
            ordered_candidates=len(value),
            held_score_sha256=digest(WORK / "val-ensembles.parquet"),
            archive_normalization_uses_7543_old_feeds=True,
        ),
    )


if __name__ == "__main__":
    main()
