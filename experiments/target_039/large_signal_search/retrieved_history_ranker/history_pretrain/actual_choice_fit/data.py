"""Materialise historical queries and shown, same-category nearest item pairs."""
import json
from pathlib import Path

import numpy as np

from .. import data as history
from ... import domain, evaluate as ev, train
from ...population.build import arr


HERE = Path(__file__).resolve().parent
WORK = history.WORK / "actual-choice-fit"
SEED = 260921
CUT = 1789689600
PARTS = np.sort(np.random.default_rng(SEED).choice(512, 256, replace=False))


def pairs(s, j, bank):
    lo, hi = s.offset[j:j+2]
    y, cat, idx, item = (v[lo:hi] for v in (s.target, s.cat, s.idx, s.iid))
    available = idx >= 0
    vec = np.zeros((len(y), 128), "f4")
    vec[available] = bank[idx[available]]
    norm = np.linalg.norm(vec, axis=1)
    available &= norm > 0
    vec /= np.maximum(norm, 1)[:,None]
    choices = []
    for p in np.flatnonzero((y>0)&available):
        alternatives = np.flatnonzero((y==0)&available&(cat==cat[p]))
        if len(alternatives):
            cos = vec[alternatives] @ vec[p]
            n = alternatives[np.lexsort((item[alternatives], -cos))[0]]
            choices.append((int(p+lo), int(n+lo)))
    return np.asarray(choices, dtype="i4").reshape(-1, 2)


def source_plan():
    excluded = np.load("/tmp/avito-production-budget-audit/excluded.npy")
    expected = np.unique(np.concatenate([arr(s,p,"uid") for s in ("val","test") for p in train.parts(s)]))
    np.testing.assert_array_equal(expected[expected>0], excluded)
    pretrain_users = np.unique(np.concatenate([np.load(history.WORK/f"{k}.npz")["buyer"] for k in ("fit","held")]))
    by_part, later = {}, []
    for part in PARTS:
        s = train.Shard("train", part)
        odds = domain.exploration(s)
        keep = (s.uid>0)&~np.isin(s.uid,excluded)&(odds>=.5)
        held = np.flatnonzero(keep&(s.timestamp>=CUT)&~np.isin(s.uid,pretrain_users))
        by_part[int(part)] = (np.flatnonzero(keep&(s.timestamp<CUT)), held)
        later.append(s.uid[held])
    banned = np.unique(np.concatenate(later))
    for part,(fit, held) in by_part.items():
        users = arr("train", part, "uid")
        by_part[part] = (fit[~np.isin(users[fit], banned)], held)
    return by_part


def materialise():
    WORK.mkdir(parents=True, exist_ok=True)
    plan = source_plan()
    bank = train.vectors("train")
    output = {k:[] for k in ("fit","held")}
    for q, (part, (fit,held)) in enumerate(plan.items()):
        s = train.Shard("train", part)
        for split, ids in (("fit",fit),("held",held)):
            feeds, matches, parents = [], [], []
            for j in ids:
                chosen = pairs(s, j, bank)
                if not len(chosen):
                    continue
                parents.extend([len(feeds)]*len(chosen))
                feeds.append(j)
                matches.append(chosen)
            if not feeds:
                continue
            feeds = np.asarray(feeds)
            pos,neg = np.concatenate(matches).T
            # Deterministic pair orientation gives ordinary binary labels for permutation.
            label = s.iid[pos] < s.iid[neg]
            row = np.stack([np.where(label,pos,neg),np.where(label,neg,pos)],axis=1)
            bounds = np.minimum(s.hlen[feeds],history.WIDTH).astype("i4")
            age = bounds[:,None]-1-np.arange(history.WIDTH)
            idx = s.hidx[feeds[:,None],np.maximum(age,0)]
            present = (age>=0)&(idx>=0)
            vectors = np.zeros((*idx.shape,128),"i1")
            vectors[present] = bank[idx[present]]
            meta = np.stack([np.where(age>=0,getattr(s,col)[feeds[:,None],np.maximum(age,0)],0)
                            for col in ("hcat","htype","hsource")], axis=-1)
            output[split].append(dict(hvec=vectors,meta=meta.astype("u1"),length=bounds.astype("u1"),
                uid=s.uid[feeds],feed=s.feed[feeds],ts=s.timestamp[feeds],ctx=np.asarray(parents,"i4"),cat=s.cat[pos],
                items=s.iid[row],vec=np.array(bank[s.idx[row]],dtype="i1"),label=label))
        if (q+1)%32==0:
            print("Staged",q+1,"of",len(plan),"shards",flush=True)
    info, rosters = {}, {}
    for split, chunks in output.items():
        offset = 0
        for ch in chunks:
            ch["ctx"] += offset
            offset += len(ch["feed"])
        a = {k:np.concatenate([ch[k] for ch in chunks]) for k in chunks[0]}
        path = WORK / f"{split}.npz"
        with path.with_suffix(".partial").open("wb") as f:
            np.savez(f,**a)
        path.with_suffix(".partial").replace(path)
        rosters[split] = np.unique(a["uid"])
        info[split] = dict(pairs=len(a["ctx"]), feeds=len(a["feed"]), buyers=len(rosters[split]),
            timestamp=[int(a["ts"].min()), int(a["ts"].max())], sha=ev.sha(path))
        assert len(np.unique(a["feed"])) == len(a["feed"]) and np.all(a["items"][:,0]<a["items"][:,1])
        assert np.all(np.bincount(a["ctx"],minlength=len(a["feed"]))>0) and np.isfinite(a["vec"]).all()
    if np.intersect1d(*rosters.values()).size or info["fit"]["timestamp"][1] >= info["held"]["timestamp"][0]:
        raise ValueError("Source holdout overlaps supervised training")
    report = dict(**info,parts=PARTS.tolist(),history_width=history.WIDTH,policy_min=.5,position_proxy_sha=domain.calibration()[1],
                  pretrained_data_sha=ev.sha(history.HERE/"data.json"), protocol_sha=ev.sha(HERE/"protocol.md"))
    ev.write_report(HERE/"data.json",report)
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    materialise()
