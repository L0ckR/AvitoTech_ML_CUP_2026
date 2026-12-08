"""Measure CPU residency and copy time for actual 8/16 full v9 shards without model training."""
import gc
import resource
from time import perf_counter

import numpy as np
import torch

from ... import evaluate as ev, train
from ...v9_stream import data
from . import group
from .schedule import HERE, plan_parts


def status():
    names = {"VmRSS","VmHWM","RssAnon","RssFile","VmSwap"}
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, val = line.partition(":")
            if key in names:
                out[key] = int(val.split()[0])/1024
    return out


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    bank = train.vectors("train")
    datasets = []
    report = {}
    start = perf_counter()
    prep_seconds = 0.
    for part in plan_parts()[:16]:
        tic = perf_counter()
        raw, ds = data.prepare("train",part,bank,"cpu")
        del raw
        prep_seconds += perf_counter()-tic
        datasets.append(ds)
        width = len(datasets)
        if width not in (1,8,16):
            continue
        gc.collect()
        before = status()
        tic = perf_counter()
        merged = group.concatenate(datasets)
        copy_seconds = perf_counter()-tic
        after = status()
        # One mixed, deterministic data gather covers real rows from every component shard.
        local = [np.flatnonzero((d.M_np>80)&(d.M_np<=96))[:2] for d in datasets]
        starts = np.r_[0,np.cumsum([len(d.M) for d in datasets])[:-1]]
        ids = np.concatenate([a+b for a,b in zip(local,starts,strict=True)])
        batch = merged.gather(ids,with_pos=True)
        np.testing.assert_array_equal(batch["cmask"].sum(1).numpy(),merged.M_np[ids])
        if any(len(x)!=2 for x in local):
            raise ValueError("Missing benchmark bucket")
        report[str(width)] = dict(source_feeds=len(merged.M),source_candidates=len(merged.c_emb),
                source_history_events=len(merged.h_emb), input_tensor_mib=sum(group.native_bytes(d) for d in datasets)/2**20,
                packed_tensor_mib=group.native_bytes(merged)/2**20, cumulative_prepare_seconds=prep_seconds,
                concatenate_seconds=copy_seconds, before_mib=before, after_mib=after, gather_rows=int(batch["cmask"].sum()))
        print(width,round(copy_seconds,3),before,after,flush=True)
        del merged, batch
        gc.collect()
    ev.write_report(HERE/"full-memory.json",dict(threads=2,device="cpu",group_sources=plan_parts()[:16],
            gather_only=True, full_shard_data_includes_all_rows=True, elapsed_seconds=perf_counter()-start,
            process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, blocks=report))


if __name__ == "__main__":
    main()
