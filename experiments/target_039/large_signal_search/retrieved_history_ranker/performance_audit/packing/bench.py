"""Time real CPU v9 AdamW updates over a small verified sample from 16 source shards."""
import argparse
import json
import resource
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ... import evaluate as ev
from ...v9_stream import learn, data
from . import group, stage
from .schedule import HERE, SEED, plan_parts, original_batches


def rss_mib():
    with open("/proc/self/status") as src:
        return next(int(line.split()[1])/1024 for line in src if line.startswith("VmRSS:"))


def load_part(name, part, expected):
    path = stage.WORK/f"{name}-{part:03d}.pt"
    if ev.sha(path) != expected:
        raise ValueError(f"Invalid benchmark input {path}")
    saved = torch.load(path,map_location="cpu",weights_only=True)
    return group.native(saved["fields"]), saved["keys"]


def check_join(datasets, keys, out):
    f0 = c0 = n = 0
    for ds, key in zip(datasets,keys,strict=True):
        if len(key["local_candidate"]) != len(ds.c_emb) or len(key["feed"]) != len(ds.M):
            raise ValueError("Invalid archived native slot mapping")
        for ids in np.array_split(np.arange(len(ds.M)),8):
            one = ds.gather(ids,with_pos=True)
            bulk = out.gather(f0+ids,with_pos=True)
            group.check_fields(one,bulk)
            np.testing.assert_array_equal(bulk["ci"].numpy()-c0, one["ci"].numpy())
            np.testing.assert_array_equal(bulk["fidx"].numpy()-f0, one["fidx"].numpy())
            n += int(bulk["cmask"].sum())
        c0 += len(ds.c_emb)
        f0 += len(ds.M)
    if n != len(out.c_emb) or len(out.M) != f0:
        raise ValueError("Unverified native candidate slots")


def main(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    lib, native, _, _ = data.sources()
    roster = json.loads((HERE/"stage.json").read_text())["parts"]
    if [r["part"] for r in roster] != plan_parts()[:16]:
        raise ValueError("Benchmark corpus differs from the first v9 source block")
    torch.manual_seed(SEED)
    model = data.source_model()
    learn.cpu_heads(model,"cpu")
    groups = [dict(params=[p for n,p in model.named_parameters() if (p.ndim>=2 and "emb" not in n)==decay],
                   weight_decay=.02 if decay else 0.) for decay in (True,False)]
    optimizer = torch.optim.AdamW(groups,lr=.001,betas=(.9,.98))
    opts = SimpleNamespace(device="cpu",micro_feeds=32,micro_slots=3072)
    warm, _ = load_part(args.sample,roster[0]["part"],roster[0]["samples"][args.sample]["native_sha"])
    # Each worker pays the same initial PyTorch/optimizer and BF16 kernel startup outside its timers.
    learn.update(model,optimizer,warm,np.arange(2),0,139360,opts,lib)
    del warm
    base_mib = rss_mib()
    train_sec = fetch_sec = pack_sec = 0.
    updates = forwards = feeds = rows = 0
    maximum_live_tensor = 0
    max_block_rss = 0.
    source_resident_lower_bound = 0
    for first in range(0,16,args.width):
        group_rows = roster[first:first+args.width]
        tic = perf_counter()
        loaded = [load_part(args.sample,r["part"],r["samples"][args.sample]["native_sha"]) for r in group_rows]
        datasets, keys = map(list,zip(*loaded))
        fetch_sec += perf_counter()-tic
        tic = perf_counter()
        merged = group.concatenate(datasets)
        eligible = np.arange(len(merged.M))
        logical = original_batches(native,merged.M_np,eligible,first)
        pack_sec += perf_counter()-tic
        maximum_live_tensor = max(maximum_live_tensor,group.native_bytes(merged))
        source_resident_lower_bound = max(source_resident_lower_bound,sum(r["full_native_tensor_bytes"] for r in group_rows))
        max_block_rss = max(max_block_rss,rss_mib())
        check_join(datasets,keys,merged)
        del keys, datasets, loaded
        tic = perf_counter()
        for ids in logical:
            n, loss = learn.update(model,optimizer,merged,ids,updates+1,139360,opts,lib)
            if not np.isfinite(loss):
                raise ValueError("Non-finite benchmark model loss")
            updates += 1
            forwards += n
            feeds += len(ids)
            rows += int(merged.M_np[ids].sum())
        train_sec += perf_counter()-tic
        del merged
    if feeds != sum(r["samples"][args.sample]["feeds"] for r in roster) or rows != sum(r["samples"][args.sample]["candidates"] for r in roster):
        raise ValueError("Unequal sample workload")
    report = dict(sample=args.sample, width=args.width, repeat=args.repeat, threads=2, model="native v9 train+backward+AdamW CPU bf16",
                  warmup_steps=1, steps=updates, physical_forwards=forwards, feeds=feeds, candidates=rows,
                  train_seconds=train_sec, read_and_sha_seconds=fetch_sec, packing_seconds=pack_sec,
                  read_pack_train_seconds=fetch_sec+pack_sec+train_sec, all_group_gathers_checked=True,
                  source_slices_tensor_mib_lower_bound=source_resident_lower_bound/2**20,
                  sample_largest_packed_tensor_mib=maximum_live_tensor/2**20, base_rss_mib=base_mib,
                  rss_after_pack_mib=max_block_rss, process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  gpu_measurement=False)
    ev.write_report(HERE/f"cpu-{args.sample}-{args.width}-r{args.repeat}.json",report)
    print(args.sample,args.width,feeds,rows,updates,forwards,round(train_sec,2),round(report["process_peak_rss_mib"],1),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample",choices=("random","tail"),required=True)
    p.add_argument("--width",choices=(1,8,16),type=int,required=True)
    p.add_argument("--repeat",type=int,choices=(1,2),default=1)
    main(p.parse_args())
