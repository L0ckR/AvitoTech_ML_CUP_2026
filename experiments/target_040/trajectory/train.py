"""Matched two-tower pretraining with genuine vs same-category substituted next feed-open events."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from avito_ranker.data import flatten

from neural_prepare import write_json
from ..full_graph.train import atomic_save, digest
from .corpus import DIM, History, ROOT, SEED


ARMS = ("permuted","next_open")
HERE = Path(__file__).resolve().parent


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(DIM,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64))
        self.item = nn.Sequential(nn.Linear(128,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64))
        self.category = nn.Embedding(54,64)
        nn.init.normal_(self.category.weight,std=.08)
        self.log_temperature = nn.Parameter(torch.tensor(np.log(12.),dtype=torch.float32))

    def query_vector(self, context):
        x = torch.cat((context[:,:384].float()*np.sqrt(128.),context[:,384:].float()*3.),dim=1)
        return F.normalize(self.query(x),dim=1)

    def item_vector(self, content, category):
        x = F.normalize(content.float(),dim=1)*np.sqrt(128.)
        return F.normalize(self.item(x)+self.category(category),dim=1)

    def scale(self):
        return self.log_temperature.exp().clamp(2.,40.)


def match(category, item, owner, rng):
    n = len(item)
    perm = np.arange(n)
    for c in np.unique(category):
        members = rng.permutation(np.flatnonzero(category==c))
        perm[members] = np.roll(members,1)
    eligible = (owner[perm]!=owner)&(item[perm]!=item)
    return perm,eligible


def supervised(logits, y, selected, owner, item, correction):
    ids = torch.from_numpy(y[selected])
    keep = torch.from_numpy(np.flatnonzero(selected))
    allowed = (owner[keep,None]!=owner[None,:]) & (item[ids,None]!=item[None,:])
    allowed[torch.arange(len(ids)),ids] = True
    scores = (logits[keep]-correction[None,:]).masked_fill(~allowed,-1e4)
    return F.cross_entropy(scores,ids),scores,ids


def epoch(models, opts, arrays, x, subset, epoch_index, train, batch):
    rng = np.random.default_rng(SEED+epoch_index if train else SEED+500)
    seq = rng.permutation(subset)
    losses = np.zeros(2)
    hits = np.zeros(2)
    seen = 0
    for lo in range(0,len(seq),batch):
        ids = seq[lo:lo+batch]
        if len(ids)<2:
            continue
        c, item, owner = (arrays[n][ids] for n in ("category","item_id","owner"))
        perm, selected = match(c,item,owner,rng)
        if not selected.any():
            continue
        target = np.arange(len(ids))
        context = torch.from_numpy(x[ids])
        raw = torch.from_numpy(arrays["content"][ids])
        category = torch.from_numpy(c.astype("i8"))
        item, owner = torch.from_numpy(item),torch.from_numpy(owner)
        correction = torch.from_numpy(arrays["log_frequency"][ids])
        with torch.set_grad_enabled(train):
            for j,(model,opt) in enumerate(zip(models,opts,strict=True)):
                logits = model.scale()*(model.query_vector(context)@model.item_vector(raw,category).T)
                assigned = perm if train and j==0 else target
                loss,scores,labels = supervised(logits,assigned,selected,owner,item,correction)
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
                    opt.step()
                else:
                    hits[j] += (scores.topk(min(10,scores.shape[1]),dim=1).indices==labels[:,None]).any(1).sum().item()
                losses[j] += loss.detach().item()*len(labels)
        seen += int(selected.sum())
    if not seen:
        raise ValueError("No eligible matched examples")
    return dict(events=seen,loss=(losses/seen).tolist(),**({} if train else {"recall_at_10":(hits/seen).tolist()}))


@torch.inference_mode()
def forecast(models, split, run):
    history = History(split)
    count = len(history.feeds)
    contexts = np.empty((count,DIM),"f2")
    for lo in range(0,count,512):
        sl = slice(lo,min(lo+512,count))
        contexts[sl] = history.contexts(history.start[sl],history.length[sl])
    q = [model.query_vector(torch.from_numpy(contexts)) for model in models]
    ci, cat, iid, fi = (flatten.read_flat(split,n) for n in ("cand_emb_idx","cand_category_id","cand_item_id","cand_fidx"))
    values = [np.empty(len(ci),"f4") for _ in models]
    for lo in range(0,len(ci),16384):
        sl = slice(lo,min(lo+16384,len(ci)))
        ix = ci[sl]
        vectors = history.bank[np.maximum(ix,0)].copy()
        vectors[ix<0] = 0
        v = torch.from_numpy(vectors)
        c = torch.from_numpy(cat[sl].astype("i8"))
        f = torch.from_numpy(fi[sl].astype("i8"))
        for j,model in enumerate(models):
            vec = model.item_vector(v,c)
            values[j][sl] = (model.scale()*(vec*q[j][f]).sum(dim=1)).numpy()
    frame = pl.DataFrame(dict(feed_id=history.feeds["feed_id"].to_numpy()[fi],item_id=iid))
    for name,score in zip(ARMS,values,strict=True):
        if not np.isfinite(score).all():
            raise ValueError("Incomplete trajectory forecast")
        frame = frame.with_columns(pl.Series(name,score))
    if frame.select(pl.struct("feed_id","item_id").n_unique()).item()!=len(frame):
        raise ValueError("Invalid assessment keys")
    out = run/(split+".parquet")
    tmp = out.with_suffix(".partial")
    frame.write_parquet(tmp)
    tmp.replace(out)
    write_json(out.with_suffix(".json"),dict(model_sha256=digest(run/"paired.pt"),prediction_sha256=digest(out),
                                             split=split,rows=len(frame)))
    print(split,len(frame),flush=True)


def train(args):
    folder = args.run/"corpus"
    receipt = json.loads((folder/"complete.json").read_text())
    x = np.load(folder/"contexts.npy",mmap_mode="r")
    with np.load(folder/"labels.npz",allow_pickle=False) as archive:
        arrays = {k:archive[k] for k in archive.files}
    if x.shape!=(receipt["events"],DIM) or any(len(a)!=len(x) for a in arrays.values()):
        raise ValueError("Incomplete trajectory corpus")
    held = arrays["owner"]%20==17
    fit, test = np.flatnonzero(~held),np.flatnonzero(held)
    # Estimate the sampling distribution from training donors only.
    unique,counts = np.unique(arrays["item_id"][fit],return_counts=True)
    where = np.searchsorted(unique,arrays["item_id"]).clip(0,len(unique)-1)
    arrays["log_frequency"] = np.log1p(np.where(unique[where]==arrays["item_id"],counts[where],0)).astype("f4")
    models,opts = [],[]
    for _ in ARMS:
        torch.manual_seed(SEED)
        model = Tower()
        models.append(model)
        opts.append(torch.optim.AdamW(model.parameters(),lr=7e-4,weight_decay=.01))
    dst = args.run/"paired.pt"
    config = dict(corpus=receipt["example_sha"],batch=args.batch,seed=SEED,learning_rate=.0007,epochs=args.epochs)
    records = []
    if dst.exists():
        saved = torch.load(dst,map_location="cpu",weights_only=True)
        if saved["config"]!=config:
            raise ValueError("Cannot resume a different trajectory experiment")
        for i,model in enumerate(models):
            model.load_state_dict(saved["models"][i])
            opts[i].load_state_dict(saved["opts"][i])
        records = saved["records"]
    for e in range(len(records),args.epochs):
        training = epoch(models,opts,arrays,x,fit,e,True,args.batch)
        validation = epoch(models,opts,arrays,x,test,e,False,args.batch)
        records.append(dict(epoch=e+1,training=training,held=validation))
        atomic_save(dst,dict(config=config,models=[m.state_dict() for m in models],opts=[o.state_dict() for o in opts],records=records))
        write_json(args.run/"training.json",dict(corpus=receipt,config=config,records=records,
                                                fit_events=len(fit),held_events=len(test),arms=ARMS))
        print(records[-1],flush=True)
    for split in args.splits:
        forecast(models,split,args.run)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=ROOT)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--splits",nargs="+",choices=("val","test"),default=["val","test"])
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    with (args.run/"training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args)
