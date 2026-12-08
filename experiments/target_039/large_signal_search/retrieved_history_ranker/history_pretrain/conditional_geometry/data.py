"""Build label-blind edges, pre-exposure features and an independent source rank proxy."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..actual_choice_fit import data as previous
from ... import domain, evaluate as ev, train
from ...population.build import arr

HERE=Path(__file__).resolve().parent
WORK=previous.history.WORK/"conditional-geometry"
START=1788825600
SEED=260924


def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-7)


def inputs(s,j,bank):
    lo,hi=s.offset[j:j+2]
    item=s.iid[lo:hi]
    order=np.argsort(item,kind="stable")
    idx=s.idx[lo:hi][order]
    vec=np.zeros((len(order),128),"f4")
    present=idx>=0
    vec[present]=bank[idx[present]]
    norm=np.linalg.norm(vec,axis=1)
    return lo+order,unit(vec),norm>0


def numeric(s,j,rows):
    x=np.nan_to_num(s.x[rows],nan=0.,posinf=0.,neginf=0.)
    r=s.rank2[rows].astype("f4")/(2*int(s.size[j]))
    return np.column_stack((x,r)).astype("f4",copy=False)


def proxy_input(s,j,rows,vec):
    f=numeric(s,j,rows)
    u=unit(s.user[j].astype("f4"))
    sim=vec@u
    return np.column_stack((f,f*f,sim,sim*sim)).astype("f4")


def train_proxy(plan,bank):
    banned=np.concatenate([arr("train",p,"uid")[r] for p,groups in plan.items() for r in groups])
    banned=np.unique(np.r_[banned,np.load("/tmp/avito-production-budget-audit/excluded.npy")])
    independent=np.setdiff1d(np.arange(512),previous.PARTS)[:32]
    xs,ys,weights,users,stamps=[],[],[],[],[]
    for p in independent:
        s=train.Shard("train",p)
        keep=(s.timestamp<START)&(s.uid>0)&~np.isin(s.uid,banned)&(domain.exploration(s)>=.5)
        for j in np.flatnonzero(keep):
            rows,vec,_=inputs(s,j,bank)
            x=proxy_input(s,j,rows,vec)
            xs.append(x);ys.append(s.target[rows]);weights.append(np.full(len(x),1/len(x),"f4"))
            users.append(s.uid[j]);stamps.append(s.timestamp[j])
    x,y,w=map(np.concatenate,(xs,ys,weights))
    w/=w.mean()
    model=LogisticRegression(C=.2,max_iter=200,solver="lbfgs").fit(x,y,sample_weight=w)
    if np.intersect1d(users,banned).size or max(stamps)>=START:
        raise ValueError("Independent proxy overlaps source")
    return model.coef_[0].astype("f4"), dict(feeds=len(xs),rows=len(x),buyers=len(np.unique(users)),last=int(max(stamps)),
                        shards=independent.tolist(),features="f1-f5, their ranks, squares and user cosine",known_buyer_overlap=0)


def edges(s,j,bank):
    rows,v,valid=inputs(s,j,bank)
    ix=np.flatnonzero(valid)
    if len(ix)<2:
        return rows,v,np.empty((0,2),"i4")
    vv=v[ix]
    similarity=vv@vv.T
    cat=s.cat[rows[ix]]
    legal=cat[:,None]==cat[None,:]
    np.fill_diagonal(legal,False)
    similarity[~legal]=-np.inf
    nearest=similarity.argmax(1)
    self=np.arange(len(ix))
    keep=(self<nearest)&(nearest[nearest]==self)&legal[self,nearest]
    return rows,v,np.stack((ix[keep],ix[nearest[keep]]),axis=1)


def features(s,j,rows,v,edge,bank):
    a,b=edge.T
    r1,r2=rows[a],rows[b]
    l=min(32,int(s.hlen[j]))
    hidx=s.hidx[j,:l]
    history=np.zeros((l,128),"f4")
    present=hidx>=0
    history[present]=bank[hidx[present]]
    good=np.linalg.norm(history,axis=1)>0
    h=unit(history[good])
    if len(h):
        affinity=8*np.minimum(v[a]@h.T,v[b]@h.T)+np.log(.95)*np.flatnonzero(good)[None,:]
        w=np.exp(affinity-affinity.max(axis=1,keepdims=True)).astype("f4")
        hist=(w@h)/w.sum(axis=1,keepdims=True)
    else:
        hist=np.zeros((len(edge),128),"f4")
    f=numeric(s,j,rows)
    return dict(items=np.stack((s.iid[r1],s.iid[r2]),axis=1),a=np.asarray(bank[s.idx[r1]]),b=np.asarray(bank[s.idx[r2]]),
        fa=f[a],fb=f[b],h=hist.astype("f2"),u=np.broadcast_to(s.user[j],(len(edge),128)).copy(),
        cat=s.cat[r1],feed=np.full(len(edge),s.feed[j],"i4"))


def source():
    WORK.mkdir(parents=True,exist_ok=True)
    plan=previous.source_plan()
    bank=train.vectors("train")
    coef,proxy_note=train_proxy(plan,bank)
    print("Independent proxy",proxy_note["feeds"],proxy_note["rows"],flush=True)
    result={k:[] for k in ("fit","held")}
    all_edges={k:0 for k in result}
    for qi,(p,groups) in enumerate(plan.items()):
        s=train.Shard("train",p)
        for name,feeds in zip(result,groups,strict=True):
            for j in feeds[s.timestamp[feeds]>=START]:
                rows,v,e=edges(s,j,bank)
                all_edges[name]+=len(e)
                if not len(e):
                    continue
                # Only this line reveals the pair's outcomes, after the graph is fixed.
                e=e[s.target[rows[e[:,0]]]!=s.target[rows[e[:,1]]]]
                if not len(e):
                    continue
                part=features(s,j,rows,v,e,bank)
                score=proxy_input(s,j,rows,v)@coef
                order=np.lexsort((s.iid[rows],-score))
                disc=np.empty(len(rows),"f4");disc[order]=1/np.log2(np.arange(len(rows))+2)
                impact=np.abs(disc[e[:,0]]-disc[e[:,1]])
                part.update(y=s.target[rows[e[:,0]]].astype("u1"), weight=(1+12*impact)/len(e),
                            importance=impact,uid=np.full(len(e),s.uid[j],"i4"),ts=np.full(len(e),s.timestamp[j],"i8"))
                result[name].append(part)
        if (qi+1)%32==0:
            print("Source shards",qi+1,flush=True)
    note,ids={},{}
    for name,chunks in result.items():
        all={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        ids[name]=np.unique(all["uid"])
        assert np.all(all["items"][:,0]<all["items"][:,1]) and np.all(all["weight"]>0)
        path=WORK/f"{name}.npz"
        with path.with_suffix(".partial").open("wb") as handle:
            np.savez(handle,**all)
        path.with_suffix(".partial").replace(path)
        note[name]=dict(edges=all_edges[name],informative=len(all["y"]),feeds=len(np.unique(all["feed"])),
                        buyers=len(ids[name]),time=[int(all["ts"].min()),int(all["ts"].max())],sha=ev.sha(path))
    if np.intersect1d(*ids.values()).size or note["fit"]["time"][1]>=note["held"]["time"][0]:
        raise ValueError("Source chronological or buyer overlap")
    ev.write_report(HERE/"source-data.json",dict(**note,proxy=proxy_note,proxy_coef=coef.tolist(),protocol_sha=ev.sha(HERE/"protocol.md")))
    print(note,flush=True)


if __name__=="__main__":
    source()
