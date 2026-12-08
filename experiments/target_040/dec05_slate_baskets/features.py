"""Measure exact co-occurrences of current-slate candidates in older, other buyers' histories."""
import hashlib
import json

import numba as nb
import numpy as np
from avito_ranker.data.flatten import read_feeds,read_flat
from scipy.sparse import csr_matrix

from ..dec04_native.panel import OUT as NATIVE
from ..dec04_signal.collaborative import roster
from ..fdx_pilot.train import write_array

OUT=NATIVE.parent/"dec05_slate_baskets"
COUNT=65536
MAX_HISTORY=128
NAMES=("log_buyers","edges","other_category_edges","total_visitors","maximum_lift","top_peers","weighted_lift")


def sha(x):
    return hashlib.sha256(np.asarray(x,dtype="<i8").tobytes()).hexdigest()


@nb.njit
def collect(candidates,ho,h,items,lookup):
    out=np.full((len(candidates),MAX_HISTORY),-1,np.int32)
    for i,feed in enumerate(candidates):
        k=0
        for j in range(min(MAX_HISTORY,h[feed])):
            raw=items[ho[feed]+j]
            if raw<0 or raw>=len(lookup):
                continue
            q=lookup[raw]
            if q>=0:
                out[i,k]=q
                k+=1
    return out


def draw():
    tab,all_ids=roster()
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        full=p["roster"]
    banned=np.concatenate([read_feeds(s)["user_id"].to_numpy() for s in ("val","test")])
    users=tab["user_id"].to_numpy()
    if not np.isin(all_ids,full).all() or np.isin(users[all_ids],banned[banned>0]).any():
        raise ValueError("Invalid source donors")
    ts=tab["timestamp"].to_numpy()
    if ts[all_ids].max()>=min(read_feeds(s)["timestamp"].min() for s in ("val","test")):
        raise ValueError("Donor after evaluation")
    q=np.unique(np.r_[read_flat("val","cand_item_id"),read_flat("test","cand_item_id")])
    if q[0]<0:raise ValueError("Unexpected item dictionary")
    lookup=np.full(q[-1]+1,-1,"i4")
    lookup[q]=np.arange(len(q),dtype="i4")
    rng=np.random.default_rng(34901)
    capacity=196608
    pool=np.sort(rng.choice(all_ids,capacity,replace=False))
    h=tab["H"].to_numpy()
    basket=collect(pool,tab["hist_off"].to_numpy(),h,read_flat("train","hist_item_id"),lookup)
    weights=np.bincount(basket[basket>=0],minlength=len(q))
    # Coverage rewards long-tail query listings. Duplicate actions of a buyer count only once.
    sorted_b=np.sort(basket,axis=1)
    first=(sorted_b>=0) & np.column_stack((np.ones(len(basket),bool),np.diff(sorted_b,axis=1)!=0))
    idf=np.log1p(capacity/(weights+1.)).astype("f4")
    signal=(idf[sorted_b.clip(min=0)]*first).sum(1)
    # Choose the random control first; select high coverage in the disjoint supply, matching those controls exactly.
    cell=((ts[pool]-ts[pool].min())//43200*16+np.digitize(h[pool],[1,8,16,32,64,96,128,192,255]))*2+(users[pool]>0)
    controls=[]
    for k in np.unique(cell):
        ids=rng.permutation(np.flatnonzero(cell==k))
        controls.append(ids[:len(ids)//2])
    eligible=np.concatenate(controls)
    ctrl=rng.choice(eligible,COUNT,replace=False)
    rest=np.ones(capacity,bool);rest[ctrl]=False
    targeted=[]
    for k,count in zip(*np.unique(cell[ctrl],return_counts=True),strict=True):
        ids=rng.permutation(np.flatnonzero(rest & (cell==k)))
        targeted.append(ids[np.argsort(-signal[ids],kind="stable")[:count]])
    chosen={"uniform":np.sort(ctrl),"targeted":np.sort(np.concatenate(targeted))}
    np.testing.assert_array_equal(np.sort(cell[chosen["uniform"]]),np.sort(cell[chosen["targeted"]]))
    meta={"common_sha":sha(full),"source_available":len(all_ids),"screened":capacity,"screen_sha":sha(pool),
          "max_history":MAX_HISTORY,"query_ids":len(q),"arms":{}}
    graphs={}
    for arm,idx in chosen.items():
        row,col=np.nonzero(first[idx])
        items=sorted_b[idx][row,col]
        mat=csr_matrix((np.ones(len(row),dtype="f4"),(items,row)),shape=(len(q),COUNT))
        if mat.data.max()!=1 or len(idx)!=COUNT:raise ValueError("Duplicate historical voter")
        graphs[arm]=mat
        meta["arms"][arm]={"feeds":COUNT,"fidx_sha":sha(pool[idx]),"unique_query_items":int(np.count_nonzero(np.diff(mat.indptr))),
                           "unique_buyer_item_edges":int(mat.nnz),"mean_selection_score":float(signal[idx].mean())}
    return q,graphs,meta


def infer(split,ids,graph):
    table=read_feeds(split)
    q=np.searchsorted(ids,read_flat(split,"cand_item_id"))
    cat=read_flat(split,"cand_category_id")
    n=table["M"].to_numpy()
    off=n.cumsum()-n
    score=np.load(NATIVE/f"distilled/exam-student/source-{split}.npy")
    counts=np.diff(graph.indptr)
    out=np.zeros((len(q),len(NAMES)),"f4")
    out[:,0]=np.log1p(counts[q])
    coverage=0
    for j,(s,m) in enumerate(zip(off,n,strict=True)):
        sl=slice(s,s+m)
        a=graph[q[sl]]
        co=(a@a.T).tocoo()
        r,c=co.row,co.col
        keep=(r!=c) & (q[sl][r]!=q[sl][c])
        r,c,b=r[keep],c[keep],co.data[keep]
        if len(r)==0:continue
        coverage+=1
        z=score[sl]
        order=np.argsort(-z,kind="stable")
        top=np.zeros(m,bool);top[order[:min(m,8)]]=True
        p=np.exp(z-z.max());p/=p.sum()
        expected=counts[q[sl][r]].astype("f8")*counts[q[sl][c]]/graph.shape[1]
        lift=np.log((b+2.)/(expected+2.)).clip(0,8).astype("f4")
        sub=out[sl]
        sub[:,1]=np.log1p(np.bincount(r,minlength=m))
        sub[:,2]=np.log1p(np.bincount(r,weights=cat[sl][r]!=cat[sl][c],minlength=m))
        sub[:,3]=np.log1p(np.bincount(r,weights=b,minlength=m))
        np.maximum.at(sub[:,4],r,lift)
        np.maximum.at(sub[:,5],r,lift*top[c])
        sub[:,6]=np.bincount(r,weights=lift*p[c],minlength=m)
    return out,{"feeds_with_edges":coverage,"feeds":len(n),"candidates_with_edges":int((out[:,1]>0).sum()),"candidates":len(q)}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    ids,graphs,meta=draw()
    print("Selected donors",meta,flush=True)
    for arm,graph in graphs.items():
        for split in ("val","test"):
            value,stats=infer(split,ids,graph)
            write_array(OUT/f"{arm}-{split}.npy",value)
            meta["arms"][arm][split]=stats
            print(arm,split,stats,flush=True)
    (OUT/"features.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
