"""Run the original frozen v9 length sampler over blocks of native train shards."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ...collab_input import pair
from ...collab_input.continue_graph import schedule as source_order
from ... import evaluate as ev
from ..v9_cpu import SHA, sources

HERE = Path(__file__).resolve().parent
DATA = Path("/tmp/avito-sequential-transducer")
SEED = 23
WIDTHS = (1, 8, 16, 512)


def plan_parts():
    return [264,335] + [int(p) for p in source_order()[:512] if p not in (264,335)]


def load_metadata():
    excluded = pair.excluded_buyers()
    val = np.unique(np.concatenate([np.load(p, mmap_mode="r") for p in sorted((DATA/"val").glob("*/uid.npy"))]))
    np.testing.assert_array_equal(val[val > 0], excluded)
    order = plan_parts()
    if sorted(order) != list(range(512)):
        raise ValueError("Invalid source plan")
    rows = []
    for part in order:
        base = DATA/"train"/f"{part:03d}"
        size, off, feed, user = (np.load(base/f"{k}.npy", mmap_mode="r") for k in ("size","offset","feed","uid"))
        np.testing.assert_array_equal(size, np.diff(off))
        mask = ~np.isin(user, excluded)
        if np.intersect1d(user[mask & (user > 0)], val[val>0]).size or np.any(~mask & (user==0)):
            raise ValueError("Invalid buyer filter")
        rows.append(dict(part=part, size=np.asarray(size), feed=np.asarray(feed), mask=mask,
                         anonymous=int(np.count_nonzero(user==0))))
    feed = np.concatenate([r["feed"] for r in rows])
    if len(np.unique(feed)) != len(feed):
        raise ValueError("Feed IDs overlap train shards")
    return rows, excluded


def original_batches(native, lengths, eligible, block_start):
    return native.SplitData.batches(SimpleNamespace(M_np=lengths), eligible, shuffle=True,
                                    rng=np.random.default_rng(SEED*137 + block_start))


def measure(rows, width, native):
    start = perf_counter()
    keyhash = hashlib.sha256()
    occupancies, capacities, buckets = [], [], []
    candidates = eligible_count = physical = 0
    for first in range(0,len(rows),width):
        group = rows[first:first+width]
        size = np.concatenate([r["size"] for r in group])
        feed = np.concatenate([r["feed"] for r in group])
        eligible = np.flatnonzero(np.concatenate([r["mask"] for r in group]))
        batches = original_batches(native, size, eligible, first)
        flat = np.concatenate(batches)
        np.testing.assert_array_equal(np.sort(flat),eligible)
        for ids in batches:
            mp = int((size[ids[0]]+15)//16*16)
            if not np.all((size[ids]+15)//16*16 == mp):
                raise ValueError("A native batch crosses candidate length buckets")
            cap = min(512,32768//mp)
            micro = max(1, min(32,3072//mp))
            physical += (len(ids)+micro-1)//micro
            capacities.append(cap)
            occupancies.append(len(ids))
            buckets.append(mp)
            keyhash.update(len(ids).to_bytes(4,"little"))
            keyhash.update(feed[ids].astype("<i4",copy=False).tobytes())
        candidates += int(size[flat].sum())
        eligible_count += len(flat)
    cap, n, mp = map(np.asarray, (capacities, occupancies, buckets))
    return dict(width=width, optimizer_steps=len(n), physical_forwards=physical, feeds=eligible_count,
                candidates=candidates, non_full=int(np.sum(n<cap)), non_full_fraction=float(np.mean(n<cap)),
                below_half_capacity=int(np.sum(2*n<cap)), below_half_fraction=float(np.mean(2*n<cap)),
                below_32_feeds=int(np.sum(n<32)), below_32_feeds_fraction=float(np.mean(n<32)),
                feeds_per_update=float(n.mean()), mean_within_batch_fill=float(np.mean(n/cap)),
                weighted_capacity_fill=float(n.sum()/cap.sum()), padded_candidate_slots=int(n@mp),
                schedule_sha=keyhash.hexdigest(), audit_seconds=perf_counter()-start)


def main():
    _, native, _, _ = sources()
    rows, excluded = load_metadata()
    results = {}
    for width in WIDTHS:
        row = measure(rows,width,native)
        replay = measure(rows,width,native)
        if row["schedule_sha"] != replay["schedule_sha"]:
            raise ValueError("Different order on deterministic replay")
        results[str(width)] = row
        print(width,row["optimizer_steps"],row["physical_forwards"],row["non_full_fraction"],flush=True)
    if results["1"]["optimizer_steps"] != 13936 or results["512"]["optimizer_steps"] != 9963:
        raise ValueError("Native vs global source schedule does not match independent baselines")
    source_counts = {row["part"]:np.bincount((row["size"][row["mask"]]+15)//16,minlength=20)[1:] for row in rows}
    capacity = np.minimum(512,32768//(16*np.arange(1,20)))
    epoch_updates = {}
    for width in WIDTHS:
        series = []
        for epoch in range(10):
            block_order = plan_parts() if epoch == 0 else np.random.default_rng(SEED+epoch).permutation(plan_parts())
            bins = np.stack([source_counts[p] for p in block_order]).reshape(-1,width,19).sum(1)
            steps = int(((bins+capacity-1)//capacity).sum())
            series.append(steps)
        if series[0] != results[str(width)]["optimizer_steps"]:
            raise ValueError("Histogram accounting disagrees with native bucket enumeration")
        epoch_updates[str(width)] = dict(each=series,total=sum(series))
    evidence = dict(source_sampler_git_blob=SHA["data"][1], frozen_source_file=native.__file__, seed=SEED,
                    excluded_known_validation_buyers=len(excluded),train_validation_buyer_overlap=0,
                    original_feeds=sum(len(r["feed"]) for r in rows), anonymous_kept=sum(r["anonymous"] for r in rows),
                    native_slot_lengths_checked=True, all_eligible_native_feed_ids_once=True,
                    full_replay_same_batches=True, first_shard_order=plan_parts()[:16], results=results,
                    ten_epoch_native_shard_orders=epoch_updates)
    ev.write_report(HERE/"schedule.json",evidence)


if __name__ == "__main__":
    main()
