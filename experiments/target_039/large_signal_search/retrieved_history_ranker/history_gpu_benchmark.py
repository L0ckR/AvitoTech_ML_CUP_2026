"""Time the native GPU input and cosine/top-16 retrieval on one real training shard."""
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch
import torch.nn.functional as F

from .history import compact_block, load_shard
from ..sequential_transducer.batches import batches
from ..sequential_transducer.data import vectors


def retrieve(block, lut, rows):
    batch = block.batch(rows)
    def lookup(key):
        idx = batch[key]
        raw = lut[idx.long().clamp_min(0)].masked_fill(idx[..., None] < 0, 0)
        return F.normalize(raw.float(), dim=-1, eps=1).to(torch.bfloat16)
    candidate = lookup('idx')
    history = lookup('hidx')
    sim = torch.bmm(candidate, history.transpose(1, 2))
    sim.masked_fill_((batch['hpad'] | (batch['hidx'] < 0))[:, None], -2)
    return sim.topk(min(16, history.shape[1]), dim=-1)


def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.set_grad_enabled(False)
    torch.ones(1, device='cuda')
    torch.cuda.synchronize()
    original = load_shard('train', 0)
    bank = vectors('train')
    start = perf_counter()
    block, lut = compact_block(original, bank, 'cuda')
    torch.cuda.synchronize()
    local = block.shard
    timing = {'card': torch.cuda.get_device_name(), 'train_part':0, 'local_lut_bytes':lut.numel(),
              'cached_compact_block_seconds':perf_counter()-start, 'input_only': True}
    for key in ('hidx', 'idx'):
        index = getattr(local,key).ravel()[::257]
        target = getattr(original,key).ravel()[::257]
        np.testing.assert_array_equal(lut[torch.from_numpy(index[index >= 0]).long().cuda()].cpu().numpy(),
                                      bank[target[target >= 0]])
        np.testing.assert_array_equal(index < 0, target < 0)
    timings = {}
    for bs in (32, 128):
        plan = list(batches(original, np.arange(len(original)), bs, np.random.default_rng(743), True))
        for rows in plan[:4]:
            retrieve(block,lut,rows)
        torch.cuda.synchronize()
        start = perf_counter()
        for rows in plan:
            retrieve(block,lut,rows)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        timings[bs] = dict(batches=len(plan), feeds=len(original), seconds=elapsed,
                           ms_per_batch=1000*elapsed/len(plan), feeds_per_second=len(original)/elapsed)
    timing['timings'] = timings
    timing['own_peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
    Path(__file__).with_name('history-gpu-benchmark.json').write_text(json.dumps(timing,indent=2)+'\n')
    print(json.dumps(timing),flush=True)


if __name__ == '__main__':
    main()
