"""Real CPU microbatches exercise both arms, checkpoint reload and deterministic replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from . import pair
from .. import train
from ..domain import exploration
from ..history import load_shard
from ..population import features


def equal_tree(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_tree(left[key],right[key])
    elif isinstance(left,(tuple,list)):
        for a,b in zip(left,right,strict=True):
            equal_tree(a,b)
    else:
        assert left == right


def main():
    torch.set_num_threads(1)
    args = SimpleNamespace(device="cpu", normalization="independent", seed=pair.SEED, microbatch=2)
    recipe, models, opts = pair.initial("cpu")
    source_bank = train.vectors("train")
    assert not source_bank.offset and source_bank.flags.c_contiguous and source_bank.dtype == np.int8
    bank = torch.from_file(str(source_bank.filename),shared=False,size=source_bank.size,
                           dtype=torch.int8).reshape(source_bank.shape)
    excluded = pair.excluded_buyers()
    steps, records = pair.SOURCE_STEPS, []
    with TemporaryDirectory() as temp:
        ck = Path(temp)/"check.pt"
        for i, part in enumerate(recipe["parts"][:2]):
            shard = load_shard("train", part, cache_root=None)
            block = train.GPUBlock(shard,"cpu")
            eligible = np.flatnonzero(~np.isin(shard.uid,excluded) & (shard.size>=25) & (shard.size<=75))
            ids = np.random.default_rng(1261).choice(eligible,6,replace=False)
            p = exploration(shard)
            def step(m, o):
                return pair.train_pair(shard,block,bank,p,ids,m,o,steps,pair.START+i,recipe,args)
            row = step(models,opts)
            if i == 0:
                records.append(row)
                pair.checkpoint(ck,recipe,records,models,opts)
            else:
                _, restarted, restarted_opts = pair.initial("cpu")
                assert pair.restore(ck,recipe,restarted,restarted_opts) == records
                assert step(restarted,restarted_opts) == row
                for n in pair.PAIR:
                    equal_tree(models[n].state_dict(),restarted[n].state_dict())
                    equal_tree([o.state_dict() for o in opts[n]], [o.state_dict() for o in restarted_opts[n]])
                records.append(row)
            steps = row["steps"]
        assert torch.count_nonzero(models["zero"].wide.weight[:, -features.DIM:]) == 0
        assert torch.count_nonzero(models["real"].wide.weight[:, -features.DIM:]) == features.DIM
    report = dict(device="cpu", source_sha=recipe["source_sha"], first_two_parts=recipe["parts"][:2],
                  records=records, applied_steps=steps-pair.SOURCE_STEPS, microbatch=2, feeds=12,
                  resumed_weights_and_optimizer_state_bitwise_equal=True, resumed_losses_bitwise_equal=True,
                  real_nonzero_new_weights=features.DIM, zero_nonzero_new_weights=0,
                  forecasts_evaluated=False)
    pair.ev.write_report(pair.HERE/"paired-smoke.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
