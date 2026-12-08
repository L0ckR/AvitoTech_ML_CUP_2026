"""Matched native v9 ablation: one preceding train exposure count, 20 shared context inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .. import evaluate as ev, train
from ..v9_stream import data, learn

HERE = Path(__file__).resolve().parent
WORK = train.WORK / "popularity-light"
CPU_CONTROL = learn.ROOT / "v9-cpu-two23"
GPU_CONTROL = learn.ROOT / "v9-adam23-gpu"
EXPOSURE = "xp_imp_c50"
BASE_PROTOCOL = learn.protocol


def sha_text(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def folder(device):
    return WORK / f"v9-pop1-23-{device}"


def control(device):
    return CPU_CONTROL if device == "cpu" else GPU_CONTROL


def new_model():
    full = data.source_model()
    lib,_,_,names = data.sources()
    cfg=dict(full.cfg)
    if tuple(cfg["xt_names"])!=tuple(names.POPULARITY_INPUTS)+tuple(names.FEED_CONTEXT_INPUTS) or cfg["xt_rel"]!=[0,3]:
        raise ValueError("Unexpected v9 control view")
    cfg.update(xt_names=[EXPOSURE,*names.FEED_CONTEXT_INPUTS],xt_rel=[],n_dense=lib.N_DENSE+2+1+20)
    # Start both arms with the same weights on every common route. The new exposure
    # receives the original random projection of the former generic co-visit count.
    with torch.random.fork_rng(devices=[]):
        pop=lib.Ranker(**cfg)
    base=lib.N_DENSE+2
    take=torch.tensor([*range(base),base+1,*range(base+8,base+8+20)])
    learned=full.state_dict()
    changed={"f_mean","f_std","c_mlp.0.weight","wide.weight"}
    updated={}
    for key,value in pop.state_dict().items():
        old=learned[key]
        if key in changed:
            old=torch.index_select(old,old.ndim-1,take)
        if old.shape!=value.shape:
            raise ValueError(f"Cannot match common starting parameters in {key}")
        updated[key]=old
    pop.load_state_dict(updated,strict=True)
    return pop


def view(dataset, counts):
    if dataset.xt.dtype!=torch.float16 or dataset.xt.ndim!=2 or dataset.xt.shape[1]!=28:
        raise ValueError("Expected the native eight popularity and twenty context columns")
    if counts.dtype!=np.uint8 or counts.shape!=(len(dataset.xt),) or counts.max()>50:
        raise ValueError("Malformed native preceding-day exposure counts")
    # Exactly the author's cap_and_log (already capped integer counts), converted
    # to the FP16 storage type of the v9 SplitData after the float32 transform.
    x=np.log1p(counts.astype(np.float32)).astype(np.float16)
    xp=torch.as_tensor(x,device=dataset.device)
    dataset.xt=torch.cat((xp[:,None],dataset.xt[:,8:]),dim=1)
    return dataset


def prepare(split,part,bank,device,context_root=None):
    from . import exposure
    raw,ds=data.prepare(split,part,bank,device,context_root)
    return raw,view(ds,exposure.read(split,int(part)))


def recipe(args,excluded):
    spec,plan=BASE_PROTOCOL(args,excluded)
    spec["full_control_donor_fields"]=spec.pop("donor_fields")
    spec.update(external_fields=[EXPOSURE,*data.sources()[3].FEED_CONTEXT_INPUTS],external_relative=[],
                exposure_definition="log1p(min(strictly earlier Moscow train-day item appearances,50)); all train for val/test",
                common_init="paired control seed; exposure takes original seq_cv_pop input projection",
                treatment_code_sha=sha_text(Path(__file__)))
    return spec,plan


def opts(device,stop):
    gpu=device=="cuda"
    return SimpleNamespace(name=folder(device).name,seed=23,epochs=10,stop=stop,device=device,threads=2,
                           micro_slots=14000 if gpu else 3072,micro_feeds=128 if gpu else 32,
                           cuda_memory_gib=10 if gpu else None,context_cache=None,context_prefetch=4 if gpu else 0,
                           build_missing=False,fetch_source=False)


def run(device,stop):
    args=opts(device,stop)
    with patch.multiple(learn,ROOT=WORK,prepare=prepare,source_model=new_model,protocol=recipe):
        learn.run(args)
    source=control(device)/"progress.json"
    trained=json.loads((folder(device)/"progress.json").read_text())
    baseline=json.loads(source.read_text())
    if baseline["recipe"].get("device_type",device)!=device:
        raise ValueError("Baseline device changed")
    for k in ("seed","epochs","schedule_sha","excluded_sha","source_blobs","micro_feeds","micro_slots",
              "updates_per_epoch","train_feeds_per_epoch","warmup","padding","normalization_first_shard_visits"):
        if baseline["recipe"][k]!=trained["recipe"][k]:
            raise ValueError(f"Mismatch in control recipe: {k}")
    for treated,full in zip(trained["records"],baseline["records"][:stop],strict=True):
        for k in ("index","part","updates","step","feeds","candidates","microbatches","eligible_sha","donor_sha",
                  "native_keys_sha","normalization_rows"):
            if treated[k]!=full[k]:
                raise ValueError(f"Exposure or training-step mismatch at shard {treated['index']}: {k}")
    print("matched",device,stop,trained["step"],sum(r["feeds"] for r in trained["records"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    p.add_argument("--stop",type=int,required=True)
    args=p.parse_args()
    run(args.device,args.stop)
