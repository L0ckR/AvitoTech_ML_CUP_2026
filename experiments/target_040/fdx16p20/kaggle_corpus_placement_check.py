"""Replay the six encoder fields from official training batches at each GPU placement boundary."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import tomllib
from types import SimpleNamespace

import numpy as np
import torch
from avito_ranker.features.trajectory_encoder import train

from .configure import UPSTREAM
from .kaggle_encoder import KaggleBatchColumns
from .kaggle_package import WORK
from .packed_targets import BatchColumns


def compare(host,placed,indices,sha=None):
    for index in indices:
        reference=host.get(index)
        actual=placed.get(index)
        if set(reference)!=set(actual) or placed.get(index) is not actual:
            raise ValueError("The batch fields or index cache changed")
        for key,original in reference.items():
            value=actual[key]
            if value.dtype!=original.dtype or not value.is_contiguous() or not torch.equal(value,original):
                raise ValueError(f"Different target or token column {key}")
            if sha is not None:
                sha.update(memoryview(value.cpu().numpy()).cast("B"))


def timings(loader,indices):
    measurements=[]
    for _ in range(3):
        torch.cuda.synchronize()
        started=perf_counter()
        for index in indices:
            loader.get(index)
        torch.cuda.synchronize()
        measurements.append(round(perf_counter()-started,5))
    return measurements


def main():
    folder=WORK/"corpus-dataset"
    load=lambda name:np.load(folder/(name+".npy"),mmap_mode="c")
    off=load("seq_off")
    tokens=[load("tok_"+name) for name in ("item","et","es")]
    packed=load("relative-targets")
    plan=SimpleNamespace(lens_np=np.diff(off),sequence_split=load("seq_split"),exclude_test=False)
    recipe=tomllib.loads((UPSTREAM/"configs/recipes/encoder.toml").read_text())
    cfg=recipe["training"]
    batches=train.CorpusOnGpu.batches(plan,cfg["token_budget"],np.random.default_rng(cfg["seed"]),
                                       recipe["corpora"]["all"]["eval_oversampling"])
    if len(batches)!=3933:
        raise ValueError("Unexpected official all-corpus epoch")
    device=torch.device("cuda:0")
    peer=torch.device("cuda:1" if torch.cuda.device_count()>1 else "cuda:0")
    cpu_rng=torch.get_rng_state()
    gpu_rng=torch.cuda.get_rng_state_all()
    fields=("items","packed","et","es")
    # Each slice ends on a history boundary so every packed future item is inside it.
    end=int(off[4096])
    probe=torch.from_numpy(np.array([[0,0,end-1,end//2],[1,17,end-2,end//3]],dtype=np.int64))
    tiers=[]
    for count in range(5):
        test=KaggleBatchColumns([a[:end] for a in tokens],packed[:end],torch.device("cpu"),4,place=False)
        capacity=sum(getattr(test,key).nbytes for key in fields[:count])
        placement=test.stage(peer,capacity)
        if list(placement)!=list(fields[:count]):
            raise ValueError("Unexpected placement tier")
        original=BatchColumns([a[:end] for a in tokens],packed[:end],torch.device("cpu"),4)
        compare(original,test,[probe,probe.flip((-1,))])
        tiers.append(list(placement))
        del test,original
    torch.cuda.empty_cache()
    host=BatchColumns(tokens,packed,device,4)
    placed=KaggleBatchColumns(tokens,packed,device,4,place=False)
    available=torch.cuda.mem_get_info(peer)[0]-(2<<30)
    storage=placed.stage(peer,max(0,available))
    if "items" not in storage:
        raise RuntimeError("Insufficient free GPU memory for the official corpus parity run")
    indices=[]
    for feed in batches[:16]:
        lengths=plan.lens_np[feed]
        steps=np.arange(lengths.max(),dtype=np.int64)
        index=np.where(steps[None,:]<lengths[:,None],off[feed,None]+steps[None,:],0)
        indices.append(torch.from_numpy(index).to(device))
    sha=hashlib.sha256()
    compare(host,placed,indices,sha)
    host_seconds=timings(host,indices)
    placed_seconds=timings(placed,indices)
    if not torch.equal(cpu_rng,torch.get_rng_state()) or any(
            not torch.equal(a,b) for a,b in zip(gpu_rng,torch.cuda.get_rng_state_all(),strict=True)):
        raise ValueError("Moving integer data consumed training RNG")
    report=dict(gpu=torch.cuda.get_device_name(peer),torch=str(torch.__version__),loaded_bytes=storage,
                complete_training_batches=len(indices),padded_positions=sum(x.numel() for x in indices),
                matching_fields=list(host.batch),fields_sha256=sha.hexdigest(),rng_unchanged=True,
                tested_placement_tiers=tiers,host_seconds=host_seconds,gpu_seconds=placed_seconds,
                timing_scope="six integer batch fields only, same official batches after warming both paths")
    Path(__file__).with_name("kaggle-corpus-placement-check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
