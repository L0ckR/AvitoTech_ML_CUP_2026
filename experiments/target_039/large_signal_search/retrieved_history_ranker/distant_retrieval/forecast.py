"""Run both matched changes through the two released networks on complete real menus."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from . import slots
from .. import evaluate as ev, train
from ..collab_input import continue_graph as graph
from ..grouped_adaptation.swa_source import profiles
from ..weight_average import forecast as network


HERE = Path(__file__).resolve().parent
WORK = train.WORK/"distant-retrieval"


@torch.inference_mode()
def stage(split):
    WORK.mkdir(exist_ok=True,parents=True)
    keys,_,_,_,receipt=profiles(split)
    destination=WORK/f"{split}.parquet"
    meta=HERE/f"{split}-forecasts.json"
    recipe=dict(split=split,reference=receipt["files_sha256"][split],slot_code=ev.sha(HERE/"slots.py"),
                forecast_code=ev.sha(Path(__file__)),protocol=ev.sha(HERE/"protocol.md"))
    if destination.exists() and meta.exists():
        cached=json.loads(meta.read_text())
        if cached["recipe"]!=recipe or cached["sha256"]!=ev.sha(destination):
            raise ValueError("Staged predictions use a different recipe")
        return
    models={seed:network.parameters(seed,512)[1].eval() for seed in (42,666)}
    for model in models.values():
        slots.install(model)
    bank = train.get_bank(split,"mmap","cpu")
    rng = np.random.default_rng(99)
    frames = []
    for part in train.parts(split):
        shard,block,lut = train.prepare(split,part,bank,"cpu")
        convert=graph.converter_for(shard)
        out={f"{arm}{seed}":np.zeros(len(shard.iid),"f4") for seed in models for arm in ("real","sham")}
        if part==0:
            out.update({f"native{seed}":np.zeros(len(shard.iid),"f4") for seed in models})
        eligible=np.zeros(len(shard.iid),bool)
        changed=np.zeros(len(shard.iid),"u1")
        for ids in train.batches(shard,np.arange(len(shard)),64,rng,False):
            batch=convert(block,ids,lut)
            cm=batch.candidate_mask
            rows=batch.candidate_row[cm].numpy()
            dense=models[42].dense_features(batch)
            with torch.autocast("cpu",dtype=torch.bfloat16):
                cosine=torch.einsum("bmd,bkd->bmk",batch.candidate_unit,batch.history_unit)*batch.history_has_embedding[:,None,:]
                route=slots.choose(batch,cosine)
                eligible[rows]=route.eligible[cm].numpy()
                changed[rows]=route.replaced[cm].numpy()
                for seed,model in models.items():
                    if part==0:
                        model.retrieval._slots=route.native
                        out[f"native{seed}"][rows]=model(batch,dense)[cm].numpy()
                    if not route.changed.any():
                        continue
                    positions=batch.candidate_row[route.changed].numpy()
                    for arm,indices in (("real",route.returned),("sham",route.control)):
                        model.retrieval._slots=indices
                        out[f"{arm}{seed}"][positions]=model(batch,dense)[route.changed].numpy()
        frame=pl.DataFrame(dict(feed_id=np.repeat(shard.feed,shard.size),item_id=shard.iid,
                                eligible=eligible,n_slots=changed,**out)).sort(ev.KEY)
        if part==0:
            src=pl.read_parquet(network.forecast_path(split,512)).join(frame.select(ev.KEY),on=ev.KEY,how="semi").sort(ev.KEY)
            for seed in models:
                np.testing.assert_array_equal(src[f"mean{seed}"].to_numpy().view("u4"),frame[f"native{seed}"].to_numpy().view("u4"))
            frame=frame.drop("native42","native666")
            print("Native first-shard parity",split,len(frame),flush=True)
        frames.append(frame)
        if (part+1)%16==0:
            print(split,part+1,"complete shards",flush=True)
    frame=pl.concat(frames).sort(ev.KEY)
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Candidate order differs from official inputs")
    path=destination.with_suffix(".partial")
    frame.write_parquet(path)
    path.replace(destination)
    ev.write_report(meta,dict(recipe=recipe,rows=len(frame),feeds=frame["feed_id"].n_unique(),
                    eligible_candidates=int(frame["eligible"].sum()),changed_candidates=int((frame["n_slots"]>0).sum()),
                    slots_replaced=int(frame["n_slots"].sum()),sha256=ev.sha(destination)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("val","test"))
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    stage(parser.parse_args().split)
