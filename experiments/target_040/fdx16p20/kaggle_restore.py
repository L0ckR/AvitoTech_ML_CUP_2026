"""Restore the real base checkpoint on Kaggle CPU while the accelerator is queued."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import tomllib

import torch
from avito_ranker.features.trajectory_encoder import train

from .encoder_memory import CompactSparseAdam
from .encoder_resume import NATIVE_SHA, SPARSE_PREFIXES
from .kaggle_encoder import DeltaSnapshots, checkpoint_chain
from .storage import digest


def main():
    source = Path(os.environ["FDX_SOURCE"])
    recipe_file = source/"configs/recipes/encoder.toml"
    recipe = tomllib.loads(recipe_file.read_text())
    seed = json.loads((source/"initial-id64.json").read_text())
    temp = max((p for p in (Path("/kaggle/temp"),Path("/tmp")) if p.is_dir()),key=lambda p:shutil.disk_usage(p).free)
    with TemporaryDirectory(dir=temp) as tmp:
        scratch = Path(tmp)
        chain = checkpoint_chain(Path("/kaggle/input"),scratch,os.environ["FDX_BASE_SHA"],1)
        pointer = chain[0]
        record = json.loads(pointer.read_text())
        identity = record["identity"]
        if (identity["model"]!="all_id64" or identity["recipe"]!=digest(recipe_file) or
                identity["trainer"]!=digest(Path(train.__file__)) or identity["trainer"]!=NATIVE_SHA or
                record["step"]!=1255 or seed["seed"]!=recipe["training"]["seed"]):
            raise ValueError("The mounted checkpoint belongs to a different training run")
        torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
        torch.manual_seed(seed["seed"])
        model = train.build_model(seed["rows"]-1,recipe["model"],recipe["variants"]["id64"])
        weights = model.id_emb.weight
        if tuple(weights.shape)!=(seed["rows"],seed["columns"]):
            raise ValueError("The initial sparse table has the wrong shape")
        dense = torch.optim.AdamW([p for n,p in model.named_parameters() if not n.startswith(SPARSE_PREFIXES)],
                                  lr=recipe["training"]["lr"],betas=(.9,.98),weight_decay=recipe["training"]["weight_decay"])
        sparse = CompactSparseAdam([weights],lr=recipe["training"]["id_lr"],folder=scratch)
        state = DeltaSnapshots(scratch/"check",identity,chain,1,float("inf"),0,seed["sha256"])
        step = state.restore(model,dense,sparse,torch.device("cpu"),7866)
        directory = pointer.parent/f"step-{step}"
        dense_record = torch.load(directory/"dense.pt",map_location="cpu",weights_only=True)
        if not torch.equal(torch.get_rng_state(),dense_record["cpu_rng"]):
            raise ValueError("CPU RNG differs after restore")
        meta = record["sparse"]["id_emb.weight"]
        checked = 0
        for filename in (meta["chunks"][0],meta["chunks"][len(meta["chunks"])//2],meta["chunks"][-1]):
            block = torch.load(directory/filename,map_location="cpu",weights_only=True)
            idx = torch.tensor([0,len(block["row"])//2,len(block["row"])-1])
            rows = block["row"][idx]
            slots = sparse.stored_rows(weights,rows)
            if not torch.equal(weights.detach()[rows],block["weight"][idx]):
                raise ValueError("Sparse weights differ after restore")
            for n in ("exp_avg","exp_avg_sq"):
                if not torch.equal(sparse.state[weights][n][slots],block[n][idx]):
                    raise ValueError(f"Restored sparse optimizer differs for {n}")
            checked += len(idx)
        if step!=1255 or sparse.state[weights]["step"]!=step or not dense.state:
            raise ValueError("Incomplete optimizer restoration")
        result = dict(step=step,device="cpu",torch=str(torch.__version__),tensor_files=len(record["sha256"]),
                      restored_sparse_rows=sparse.used[weights],dense_optimizer_entries=len(dense.state),
                      source_base_sha256=digest(pointer),initial_weight_sha256=seed["sha256"],checked_sparse_rows=checked,
                      cuda_rng_bytes=dense_record["cuda_rng"].numel(),
                      cuda_rng_sha256=hashlib.sha256(dense_record["cuda_rng"].numpy().tobytes()).hexdigest())
        if result["cuda_rng_bytes"]==0:
            raise ValueError("Missing saved CUDA RNG")
        dest=Path("/kaggle/working/fdx-restored-checkpoint.json")
        dest.write_text(json.dumps(result,indent=2)+"\n")
        print(result,flush=True)


if __name__=="__main__":
    main()
