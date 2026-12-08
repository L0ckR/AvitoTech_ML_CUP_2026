"""Frozen next-item preferences and chronological graph inputs for val/test fine-tuning."""
from dataclasses import replace
from functools import lru_cache

import numpy as np
import polars as pl
import torch

from research.semantic_ids_20261118 import quantize
from ...prefix_item_choice import data as prefix
from ...prefix_item_choice.model import CONTEXT, Sequence
from .. import inputs, train
from ..collab_input.adapter import CollabInput, check_coordinates
from ..evaluate import sha
from ..history import _paths
from ..population import features

CHECKPOINT = prefix.WORK / "organic-ordered.pt"
BOOK = quantize.HERE / "codebooks.npz"
CHECKPOINT_SHA = "60964686b762a3a59a5cb979e1d1dbf908f74bbe0ab8affb4ccbe17e8895d48d"
BOOK_SHA = "a4aea6cc15f01ffd8d5b12da16634e3ccd524c09b0d9b87718c562644e2024d0"
NAMES = (*features.NAMES, "next_item_cosine", "next_item_z", "next_item_present")


def add_branch(source):
    """Attach the MIT ranker's zero-final-layer extras branch while preserving common weights."""
    if source.config.n_finetune_extras:
        raise ValueError("Source checkpoint already has fine-tune extras")
    model = inputs.Ranker(source.config.with_finetune_extras(len(NAMES))).to(source.dense_mean)
    mismatch = model.load_state_dict(source.state_dict(), strict=False)
    if mismatch.unexpected_keys or set(mismatch.missing_keys) != {"finetune_mlp."+k for k in model.finetune_mlp.state_dict()}:
        raise ValueError("Incompatible non-extra source parameters")
    model.inference_domain = source.inference_domain
    return model.train(source.training)


def trainable_top_and_extras(model):
    """Unfreeze the existing upper layers and the newly attached branch explicitly."""
    from ..adapt import tune_only_top
    tune_only_top(model)
    model.finetune_mlp.train().requires_grad_(True)
    return {n:p for n,p in model.named_parameters() if p.requires_grad}


@lru_cache(maxsize=2)
def split_bank(split):
    if split not in ("val", "test"):
        raise ValueError("Registered for held-out val/test feeds only")
    return train.vectors(split)


class TrajectoryEncoder:
    def __init__(self, device="cpu"):
        if sha(CHECKPOINT) != CHECKPOINT_SHA or sha(BOOK) != BOOK_SHA:
            raise ValueError("The trajectory encoder or the train-only RQ codebook differs from the audited files")
        self.device = torch.device(device)
        self.seq = Sequence()
        self.seq.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
        self.seq.to(device).eval().requires_grad_(False)
        with np.load(BOOK) as z:
            self.books = tuple(z[n].copy() for n in ("first", "second"))

    @torch.inference_mode()
    def scores(self, shard):
        check_coordinates(shard)
        s, part = shard.split, shard.part
        raw_bank = split_bank(s)
        feeds, packed = prefix.history(_paths(s)[part], pl.Series(shard.feed))
        order = np.argsort(feeds)
        take = order[np.searchsorted(feeds[order], shard.feed)]
        if len(feeds) != len(shard) or not np.array_equal(feeds[take],shard.feed):
            raise ValueError("Trajectory histories do not match the native feed keys")
        h, cat, kind, source = [a[take] for a in packed]
        items = features.arr(s, part, "idx")
        used = np.unique(np.r_[items, h.ravel()])
        used = used[used >= 0]
        if len(used) and used[-1] >= len(raw_bank):
            raise IndexError("Invalid split-local item embedding index")
        v = np.zeros((len(used)+1,128),np.int8)
        v[1:] = raw_bank[used]
        rq = quantize.encode(v,self.books)
        codes = np.where(rq[:,0] >= 0,1+64*rq[:,0]+rq[:,1],0).astype(np.int64)
        def tensor(x):
            return torch.as_tensor(x,device=self.device)
        def remap(x):
            return np.where(x >= 0, 1+np.searchsorted(used,x),0)
        bank = tensor(v), tensor(codes)
        history = dict(history=tensor(remap(h)), cat=tensor(cat), type=tensor(kind), source=tensor(source))
        states = []
        for first in range(0,len(shard),256):
            owner = torch.arange(first,min(first+256,len(shard)),device=self.device)
            states.append(self.seq.state(owner,torch.full_like(owner,-1),history,bank,False))
        states = torch.cat(states)
        candidates = remap(items)
        owners = np.repeat(np.arange(len(shard)),shard.size)
        valid = (candidates > 0) & (codes[candidates] > 0) & (h[:,:CONTEXT]>=0).any(axis=1)[owners]
        cosine = np.zeros(len(items),np.float32)
        for first in range(0,len(items),8192):
            sl = slice(first,first+8192)
            target = self.seq.target(tensor(candidates[sl]),bank)
            cosine[sl] = (states[tensor(owners[sl])]*target).sum(1).cpu().numpy()
        cosine[~valid] = 0
        off = shard.offset[:-1]
        count = np.maximum(np.add.reduceat(valid.astype("i4"),off),1)
        mean = np.add.reduceat(cosine.astype("f8"),off)/count
        centered = (cosine-mean[owners])*valid
        sd = np.sqrt(np.add.reduceat(centered**2,off)/count)
        z = centered / np.where(sd>1e-6,sd,1.)[owners]
        out = np.column_stack((cosine,np.clip(z,-5,5),valid)).astype("f4")
        if not np.isfinite(out).all():
            raise ValueError(f"Invalid trajectory inputs for {s}-{part}")
        return out


class FineTuneInputs:
    def __init__(self, block, encoder):
        self.graph = CollabInput(block)
        self.trajectory = torch.as_tensor(encoder.scores(block.shard),device=block.device)

    def attach(self, batch, mode="full"):
        if mode not in ("full", "graph", "zero"):
            raise ValueError("Choose full, graph-only or zero extras")
        pool = self.graph.values[batch.candidate_row].float().clamp_(-10,10)
        next_item = self.trajectory[batch.candidate_row]
        if mode == "zero":
            pool = torch.zeros_like(pool)
        if mode != "full":
            next_item = torch.zeros_like(next_item)
        extras = torch.cat((pool,next_item),dim=-1).masked_fill_(~batch.candidate_mask[...,None],0.)
        return replace(batch, finetune_extras=extras)
