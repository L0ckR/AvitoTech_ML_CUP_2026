"""Compare the original and compact embedding addresses on complete, real validation feeds."""
from dataclasses import fields
import json
from pathlib import Path
import time

import numpy as np
import torch

from .batching import budgeted_batches
from .inputs import convert, new_model
from .train import get_bank, prepare, restore_weights


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    bank = get_bank("val", "device")
    if not isinstance(bank, torch.Tensor):
        raise RuntimeError("GPU bank unavailable for parity check")
    start = time.monotonic()
    shard, direct, _ = prepare("val", 0, bank, device)
    torch.cuda.synchronize()
    direct_time = time.monotonic() - start
    start = time.monotonic()
    _, compact, lut = prepare("val", 0, get_bank("val"), device)
    torch.cuda.synchronize()
    compact_time = time.monotonic() - start
    model = new_model().to(device).eval()
    restore_weights(model, "retr16-muon42", 4, device)
    scores = 0
    n_fields = 0
    for ids in budgeted_batches(shard,np.arange(len(shard)),24,np.random.default_rng(83),False):
        lhs, rhs = convert(direct,ids,bank), convert(compact,ids,lut)
        for field in fields(lhs):
            a, b = getattr(lhs,field.name), getattr(rhs,field.name)
            if a is not None:
                if not torch.equal(a,b):
                    raise AssertionError(field.name)
            elif b is not None:
                raise AssertionError(field.name)
        n_fields = len(fields(lhs))
        ld, rd = model.dense_features(lhs), model.dense_features(rhs)
        assert torch.equal(ld,rd)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ls, rs = model(lhs,ld), model(rhs,rd)
        assert torch.equal(ls,rs)
        scores += int(lhs.candidate_mask.sum())
    assert scores == len(shard.iid)
    report = dict(split="val", part=0, feeds=len(shard), candidates=scores,
                  candidate_and_history_vectors_included=True, checked_batch_fields=n_fields,
                  model_scores_bitwise_equal=True, direct_prepare_seconds=direct_time,
                  compact_prepare_seconds=compact_time, device_table_bytes=bank.numel())
    Path(__file__).with_name("bank-parity.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__ == "__main__":
    main()
