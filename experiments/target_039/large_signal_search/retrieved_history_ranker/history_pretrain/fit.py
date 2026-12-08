"""Fit the original content-tower and causal history encoder with two future-event targets."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from . import data
from .. import evaluate as ev
from ..v9_stream.gru501.pre2_window.encoder import original


def network():
    return original()["SeqEncoder"](n_id=0, d=96, nl=2, nh=4, heads=data.HEADS)


def tensor(values):
    return torch.from_numpy(np.ascontiguousarray(values))


def item_rep(model, vectors, categories):
    observed = vectors.ne(0).any(-1)
    return model.item_rep(vectors, observed, categories.long(), None)


def query(model, vectors, meta, lengths):
    items = item_rep(model, vectors, meta[..., 0])
    hidden = model.encode(items, meta[..., 1].long(), meta[..., 2].long())
    row = torch.arange(len(lengths))
    return {head:model.query(hidden[row, lengths.long()], head) for head in data.HEADS}


def example(batch, rows):
    return [tensor(batch[key][rows]) for key in ("vector", "meta", "length", "target", "buyer")]


def epoch(model, optimizer, values, rng):
    model.train()
    losses = []
    order = rng.permutation(len(values["length"]))
    for start in range(0, len(order), 96):
        rows = order[start:start+96]
        if len(rows) < 2:
            continue
        vec, meta, length, targets, buyer = example(values, rows)
        q = query(model, vec[:, :data.WIDTH], meta[:, :data.WIDTH], length)
        positive = model.out_vec(item_rep(model, vec[:, -2:], meta[:, -2:, 0]))
        loss = 0.
        for k, head in enumerate(data.HEADS):
            key = targets[:,k]
            forbidden = (key[:,None] == key[None,:]) | (buyer[:,None] == buyer[None,:])
            forbidden.fill_diagonal_(False)
            logits = (q[head] @ positive[:,k].T) * model.logit_scale.exp().clamp(max=100.)
            loss = loss + .5 * F.cross_entropy(logits.masked_fill(forbidden, -1e4), torch.arange(len(rows)))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    return dict(updates=len(losses), mean_loss=float(np.mean(losses)))


def matched_queries(lengths, buyers):
    """Swap entire observed sequences; keep the original candidate set fixed."""
    rng = np.random.default_rng(data.SEED)
    result = np.full(len(lengths), -1, "i8")
    bands = np.digitize(lengths, [1, 8, 16, data.WIDTH])
    for band in np.unique(bands):
        ids = rng.permutation(np.flatnonzero(bands == band))
        for shift in range(1, len(ids)):
            donor = np.roll(ids, shift)
            if ((buyers[ids] != 0) & (buyers[ids] == buyers[donor])).any():
                continue
            result[ids] = donor
            break
    if (result < 0).any() or (result == np.arange(len(lengths))).any() or len(np.unique(result)) != len(result):
        raise ValueError("A history-length group lacks a distinct donor")
    return result


@torch.no_grad()
def history_score(model, values):
    model.eval()
    query_rows = {head:[] for head in data.HEADS}
    future, raw, pooled = [], [], []
    for start in range(0, len(values["length"]), 192):
        vec, meta, length, _, _ = example(values, slice(start,start+192))
        q = query(model, vec[:, :data.WIDTH], meta[:, :data.WIDTH], length)
        for head in data.HEADS:
            query_rows[head].append(q[head].numpy())
        future.append(model.out_vec(item_rep(model, vec[:, -2:], meta[:, -2:, 0])).numpy())
        raw.append(F.normalize(vec[:, -2:].float(), dim=-1).numpy())
        age = length[:,None].long()-1-torch.arange(data.WIDTH)
        weighted = F.normalize(vec[:, :data.WIDTH].float(),dim=-1) * ((.9**age.clamp_min(0))*(age>=0))[:,:,None]
        pooled.append(F.normalize(weighted.sum(1),dim=-1).numpy())
    future, raw, pooled = map(np.concatenate, (future,raw,pooled))
    swapped = matched_queries(values["length"], values["buyer"])
    results = {}
    for k, head in enumerate(data.HEADS):
        q = np.concatenate(query_rows[head])
        rng = np.random.default_rng(data.SEED+k)
        alternatives = np.full(len(q), -1, "i8")
        cat = values["meta"][:,data.WIDTH+k,0]
        item = values["target"][:,k]
        for category in np.unique(cat):
            ids = rng.permutation(np.flatnonzero(cat==category))
            for shift in range(1,len(ids)):
                other = np.roll(ids,shift)
                valid = (alternatives[ids]<0) & (item[other]!=item[ids]) & (values["buyer"][other]!=values["buyer"][ids])
                alternatives[ids[valid]] = other[valid]
                if (alternatives[ids]>=0).all():
                    break
        ids = np.flatnonzero(alternatives>=0)
        donor = alternatives[ids]
        def accuracy(queries, vectors):
            margin = np.einsum("ij,ij->i",queries[ids],vectors[ids]-vectors[donor])
            return float(np.mean((margin>0)+.5*(margin==0)))
        results[head] = dict(pairs=len(ids), model=accuracy(q,future[:,k]),
                             swapped=accuracy(q[swapped],future[:,k]), cosine=accuracy(pooled,raw[:,k]))
    return results


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(data.SEED)
    card = json.loads((data.HERE/"data.json").read_text())
    sets = {}
    for name in ("fit","held"):
        path = data.WORK/f"{name}.npz"
        if ev.sha(path) != card[name]["sha256"]:
            raise ValueError("Historical training inputs changed")
        with np.load(path) as saved:
            sets[name] = dict(saved)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    rng = np.random.default_rng(data.SEED)
    records = []
    for index in range(4):
        record = epoch(model,optimizer,sets["fit"],rng)
        records.append(record)
        print("completed epoch",index+1,record,flush=True)
    path = data.WORK/"content-encoder.pt"
    torch.save(model.state_dict(),path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)
    result = dict(epochs=records,parameters=sum(p.numel() for p in model.parameters()),architecture="upstream content-only 96x2",
                  heldout=history_score(model,sets["held"]), weights_sha=ev.sha(path), data_sha=ev.sha(data.HERE/"data.json"))
    ev.write_report(data.HERE/"fit.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    main()
