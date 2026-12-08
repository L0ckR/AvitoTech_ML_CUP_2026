"""Run the fixed three-member comparison on the two official final periods."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from ....r02_tuning import run as core
from ....choice_expert.evaluate import R02
from ....target_guided_updates.evaluate import TUNE_END, digest

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-buyer-bagging-outer")
SEEDS = (42, 666, 2026)


def save(name, details):
    path = HERE / (name + ".json")
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def basis():
    return core.setup()


def source(z):
    ids = z["final_train"]
    hold = z["final_hold"]
    d = z["data"]
    assert np.array_equal(np.unique(ids), np.sort(ids)) and len(ids) == 7533 and len(hold) == 6880
    df = d.feeds
    uid = df["user_id"].to_numpy()
    feed = df["feed_id"].to_numpy()
    t = df["timestamp"].to_numpy()
    assert not np.intersect1d(uid[ids][uid[ids] > 0], uid[hold][uid[hold] > 0]).size
    assert t[ids].max() < t[hold].min()
    assert (int((t[hold] <= TUNE_END).sum()), int((t[hold] > TUNE_END).sum())) == (2069, 4811)
    return ids, hold, uid, feed, t


def index(z):
    from ..earlier.common import partition

    ids, hold, uid, feed, time = source(z)
    fold = partition(feed, uid, ids)
    assert len(fold) == len(ids) and set(fold) == {0, 1, 2}
    assert not any(
        np.intersect1d(
            uid[ids[fold == q]][uid[ids[fold == q]] > 0], uid[ids[fold != q]][uid[ids[fold != q]] > 0]
        ).size
        for q in range(3)
    )
    assert (np.stack([fold != k for k in range(3)]).sum(0) == 2).all()
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "roster.npz"
    content = dict(fit=ids, hold=hold, fold=fold, feed=feed, user=uid, time=time)
    if not path.exists():
        temp = path.with_suffix(".partial.npz")
        np.savez(temp, **content)
        temp.replace(path)
    with np.load(path) as roster:
        for k, v in content.items():
            assert np.array_equal(roster[k], v)
    info = dict(
        fit_feeds=len(ids),
        fit_distinct_known_buyers=np.unique(uid[ids][uid[ids] > 0]).size,
        fit_anonymous_feeds=int((uid[ids] == 0).sum()),
        held_feeds=len(hold),
        held_early=int((time[hold] <= TUNE_END).sum()),
        held_late=int((time[hold] > TUNE_END).sum()),
        max_fit_timestamp=int(time[ids].max()),
        min_held_timestamp=int(time[hold].min()),
        fold_feeds=np.bincount(fold).tolist(),
        two_bags_per_feed=True,
        roster_sha256=digest(path),
        production_models={str(k): digest(R02 / f"seed-{k}/pretrained.pt") for k in SEEDS},
    )
    save("roster", info)
    return ids, hold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--roster-only", action="store_true")
    parser.add_argument(
        "--after-earlier",
        action="store_true",
        help="Start GPU work when the historical experiment finishes and releases most VRAM",
    )
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    z = basis()
    ids, hold = index(z)
    if args.roster_only:
        return
    from ..earlier.common import run_family, attest_interrupted_bags

    if args.after_earlier:
        other = Path("/tmp/avito-buyer-bagging-earlier")
        print("OUTER_WAITING_FOR_EARLIER", flush=True)
        while not all(
            (other / f"seed-{s}.json").is_file() and (other / f"seed-{s}.npz").is_file() for s in SEEDS
        ):
            time.sleep(5)
        while True:
            used, total = map(
                int,
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                    text=True,
                )
                .strip()
                .split(","),
            )
            if used < 0.30 * total:
                break
            time.sleep(5)
        print("OUTER_GPU_AVAILABLE", used, total, flush=True)
    # This member was written by the same parent, split, budget and shared training
    # procedure immediately before GPU occupancy forced serialization of both runs.
    if (WORK / "seed-42-bag0.pt").is_file() and not (WORK / "seed-42-bag0.json").exists():
        attest_interrupted_bags(z, 42, ids, WORK, members=[0])

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.80)
    for seed in args.seeds:
        if (WORK / f"seed-{seed}.npz").is_file() and (WORK / f"seed-{seed}.json").is_file():
            continue
        state = torch.load(R02 / f"seed-{seed}/pretrained.pt", map_location="cpu", weights_only=True)
        assert (
            state["feature_names"] == z["p"]["feature_names"]
            and state["normalization"] == z["p"]["normalization"]
        )
        print("OUTER_SEED", seed, "START", flush=True)
        run_family(z, state, seed, ids, hold, WORK)
        print("OUTER_SEED", seed, "DONE", flush=True)
    if all((WORK / f"seed-{s}.json").is_file() and (WORK / f"seed-{s}.npz").is_file() for s in SEEDS):
        from .evaluate import compute

        compute()


if __name__ == "__main__":
    main()
