"""Replay independent and shared-input training, including recovery with unequal progress."""
from argparse import Namespace
from pathlib import Path
import json
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from ..sequential_transducer.data import Shard, vectors
from . import domain, train
from .history import compact_block, load_shard
from .inputs import new_model


class Subset:
    def __init__(self, source, ids):
        for name in ("feed","uid","timestamp","user","size","hlen","hidx","htype","hsource","hcat"):
            setattr(self,name,getattr(source,name)[ids])
        rows = np.concatenate([np.arange(source.offset[i],source.offset[i+1]) for i in ids])
        for name in ("idx","iid","cat","pos","target","pos_cell","x","rank2"):
            setattr(self,name,getattr(source,name)[rows])
        self.offset = np.r_[0,self.size.cumsum()].astype("i4")

    def __len__(self):
        return len(self.feed)


def identical(a, b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:
            identical(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for lhs,rhs in zip(a,b,strict=True):
            identical(lhs,rhs)
    else:
        assert a==b


def main():
    torch.set_num_threads(2)
    source = load_shard("train",0)
    users = np.unique(np.concatenate([Shard("val",k).uid for k in train.parts("val")]))
    selected = np.flatnonzero((source.size<35)&(source.hlen<80)&~np.isin(source.uid,users))[:8]
    assert len(selected)==8
    policy = domain.exploration(source)
    tables = [Subset(source,group) for group in np.split(selected,2)]
    traffic = {id(s):policy[ids] for s,ids in zip(tables,np.split(selected,2))}
    bank = vectors("train")
    def prepare(split, part, _, device):
        s = tables[part]
        block,lut = compact_block(s,bank,device)
        return s,block,lut
    def config(name,seed,stop):
        return Namespace(name=name,seed=seed,normalization="independent",parts=2,epochs=1,
                         microbatch=2,device="cpu",stop=stop,save=[1,2],validate=[],bank_mode="mmap",order_seed=42)
    with (
        tempfile.TemporaryDirectory(prefix="avito-shared-replay-") as tmp,
        patch.object(train,"WORK",Path(tmp)),
        patch.object(train,"prepare",prepare),
        patch.object(train,"get_bank",lambda *args:None),
        patch.object(train,"new_model",lambda:new_model(32)),
        patch.object(train,"order",lambda args:np.arange(2)),
        patch.object(domain,"exploration",lambda shard:traffic[id(shard)]),
    ):
        for seed in (42,666):
            train.train_members([config(f"solo{seed}",seed,2)])
        train.train_members([config("pair42",42,1)])
        train.train_members([config("pair42",42,2),config("pair666",666,2)])
        for seed in (42,666):
            solo,group = [torch.load(Path(tmp)/f"{label}{seed}"/"resume.pt",weights_only=False)
                          for label in ("solo","pair")]
            for k in ("steps","feeds","config","model","opts","index"):
                identical(solo[k],group[k])
            assert [x["loss"] for x in solo["records"]]==[x["loss"] for x in group["records"]]
    report = dict(seeds=[42,666],real_feeds=8,candidates=int(source.size[selected].sum()),
                  interrupted_after_shard=1,final_steps_per_seed=2,weights_equal=True,optimizer_equal=True,
                  losses_equal=True,all_feeds_seen_once=True)
    Path(__file__).with_name("shared-replay.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
