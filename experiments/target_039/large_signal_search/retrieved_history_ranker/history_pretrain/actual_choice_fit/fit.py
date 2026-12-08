"""Fine-tune the fixed FE model on real nearest-shown pair outcomes and matched shuffled labels."""
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import data
from .. import fit as history_fit
from ... import evaluate as ev


def pretrained():
    note = json.loads((data.history.HERE/"fit.json").read_text())
    path = data.history.WORK/"content-encoder.pt"
    if ev.sha(path)!=note["weights_sha"] or note["data_sha"]!=ev.sha(data.history.HERE/"data.json"):
        raise ValueError("Pretrained encoder weights or provenance changed")
    model = history_fit.network()
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"),strict=True)
    return model


def oriented_logits(model, values, rows):
    context = values["ctx"][rows]
    vec,meta,length = [history_fit.tensor(values[k][context]) for k in ("hvec","meta","length")]
    query = history_fit.query(model,vec,meta,length)["fe"]
    vectors = history_fit.tensor(values["vec"][rows])
    cats = history_fit.tensor(values["cat"][rows]).long()[:,None].expand(-1,2)
    items = model.out_vec(history_fit.item_rep(model,vectors,cats))
    return (query*(items[:,0]-items[:,1])).sum(-1) * model.logit_scale.exp().clamp(max=100)


def false_labels(values):
    labels = values["label"].copy()
    rng = np.random.default_rng(data.SEED+1)
    for cat in np.unique(values["cat"]):
        which = np.flatnonzero(values["cat"]==cat)
        labels[which] = rng.permutation(labels[which])
        assert labels[which].sum() == values["label"][which].sum()
    return labels


def train_one(values, mode, dataset_sha):
    model = pretrained()
    model.train()
    torch.manual_seed(data.SEED)
    rng = np.random.default_rng(data.SEED)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.01)
    label = values["label"] if mode=="real" else false_labels(values)
    weight = (1./np.bincount(values["ctx"])[values["ctx"]]).astype("f4")
    weight /= weight.mean()
    path = data.WORK/f"{mode}.pt"
    note_path = data.HERE/f"{mode}.json"
    if path.exists() and note_path.exists():
        old = json.loads(note_path.read_text())
        if old["sha"]!=ev.sha(path) or old["data_sha"]!=dataset_sha or old["protocol_sha"]!=ev.sha(data.HERE/"protocol.md"):
            raise ValueError("Existing actual-choice fit has different content")
        model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"),strict=True)
        return model
    losses = []
    start = time.monotonic()
    for e in range(2):
        indices = rng.permutation(len(label))
        avg = 0.
        for lo in range(0,len(indices),128):
            rows = indices[lo:lo+128]
            logits = oriented_logits(model,values,rows)
            w = history_fit.tensor(weight[rows])
            loss = F.binary_cross_entropy_with_logits(logits, history_fit.tensor(label[rows].astype("f4")),weight=w)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            avg += loss.detach().item()*len(rows)
            if (lo//128+1)%200==0:
                print(mode,e+1,"updates",lo//128+1,"/",(len(indices)+127)//128, flush=True)
        losses.append(avg/len(label))
        print(mode,e+1,"loss",losses[-1], flush=True)
    torch.save(model.state_dict(),path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)
    ev.write_report(note_path,dict(mode=mode, loss=losses, seconds=time.monotonic()-start,sha=ev.sha(path),
        epochs=2, updates_per_epoch=(len(label)+127)//128, data_sha=dataset_sha, seed=data.SEED,
        fraction_label_changes=float(np.mean(label!=values["label"])), protocol_sha=ev.sha(data.HERE/"protocol.md"),
        pretrain_sha=ev.sha(data.history.WORK/"content-encoder.pt")))
    return model


def accuracy(correct, context):
    sizes=np.bincount(context)
    if not (sizes>0).all():
        raise ValueError("Empty feed in pair accuracy")
    return dict(pairs=len(context),feeds=len(sizes),pair_micro=float(correct.mean()),
                pair_macro=float((np.bincount(context,weights=correct)/sizes).mean()))


@torch.inference_mode()
def source(model, values):
    model.eval()
    score = np.concatenate([oriented_logits(model,values,slice(lo,lo+192)).numpy() for lo in range(0,len(values["ctx"]),192)])
    signed = np.where(values["label"],score,-score)
    return accuracy((signed>0)+.5*(signed==0),values["ctx"])


def main():
    card=json.loads((data.HERE/"data.json").read_text())
    if card["protocol_sha"]!=ev.sha(data.HERE/"protocol.md"):
        raise ValueError("Frozen protocol changed")
    sets = {}
    for name in ("fit","held"):
        path = data.WORK/f"{name}.npz"
        if ev.sha(path)!=card[name]["sha"]:
            raise ValueError("Source data changed")
        with np.load(path) as a:
            sets[name]=dict(a)
    perf={"pretrained":source(pretrained(),sets["held"])}
    for name in ("real","shuffled"):
        model=train_one(sets["fit"],name,card["fit"]["sha"])
        perf[name]=source(model,sets["held"])
        print(name,perf[name],flush=True)
    ev.write_report(data.HERE/"source.json",dict(accuracy=perf,independent_dates=card["held"]["timestamp"],
             reference_pretrain_sha=ev.sha(data.history.WORK/"content-encoder.pt"), data_sha=ev.sha(data.HERE/"data.json")))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
