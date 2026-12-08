"""Measure backpropagation memory on complete real slates at width 192."""
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from experiments.target_039.large_signal_search.retrieved_history_ranker import inputs
from experiments.target_039.large_signal_search.retrieved_history_ranker.history import compact_block
from experiments.target_039.large_signal_search.retrieved_history_ranker.train import train_loss
from ..raw_shards import load_shard, vectors
from ..donors import DonorIndex
from .train import BoundModel, make_model
from neural_prepare import write_json


def bench():
    root = Path(".cache/target040/raw/competition")
    physical_free = int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free",
                                                "--format=csv,noheader,nounits"],text=True).splitlines()[0])
    cap = min(1024, physical_free-900)
    if cap<512:
        raise RuntimeError(f"Need at least 1412 free MiB for probe, found {physical_free}")
    torch.cuda.set_per_process_memory_fraction(cap*2**20 / torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(2)
    model = make_model(192,601,"cuda")
    shard = load_shard(root,"val",sorted((root/"val/impressions").glob("part-*.parquet"))[0])
    block, bank = compact_block(shard,vectors(root,"val"),"cuda")
    wrap = BoundModel(model,torch.tensor(DonorIndex().for_shard(shard),device="cuda"))
    p = np.full(len(shard), .5, dtype="f4")
    probes = []
    for desired in (32,96,300):
        order = np.argsort(np.abs(shard.size-desired),kind="stable")
        for count in (4,8,16,24,32):
            chosen = order[:count]
            if count*int(shard.size[chosen].max())>6500:
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model.zero_grad(set_to_none=True)
            begun = perf_counter()
            rec = dict(feeds=count, candidate_slots=int(count*shard.size[chosen].max()),
                       history_slots=int(count*shard.hlen[chosen].max()))
            try:
                batch = inputs.convert(block,chosen,bank,p)
                loss, _ = train_loss(wrap,batch,.5)
                loss.backward()
                torch.cuda.synchronize()
                rec.update(allocated_mib=torch.cuda.max_memory_allocated()//2**20,
                           reserved_mib=torch.cuda.max_memory_reserved()//2**20,
                           seconds=round(perf_counter()-begun,3))
                del batch, loss
            except torch.cuda.OutOfMemoryError:
                rec.update(oom=True)
            probes.append(rec)
            if rec.get("oom"):
                break
    result = dict(device=torch.cuda.get_device_name(),physical_free_at_start_mib=physical_free,
                  allocator_limit_mib=cap, includes_model_and_val_shard=True, probes=probes)
    write_json(Path(__file__).with_name("batch-memory.json"), result)
    print(result, flush=True)


if __name__ == "__main__":
    bench()
