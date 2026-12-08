"""Recover stable item groups from repeated exact f2 equalities across independent buyers."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix, csr_matrix, triu
from scipy.sparse.csgraph import connected_components

from ..market.graph import RAW_VAL, ROSTER


WORK = Path("/tmp/avito-f2-entity")
HERE = Path(__file__).resolve().parent
HEAD = 65536


def incidence(row,col,shape):
    mat = coo_matrix((np.ones(len(row),np.float32),(row,col)),shape=shape).tocsr()
    mat.data.fill(1.)
    return mat


def prepare():
    files = list(json.loads(ROSTER.read_text()).values())
    val = pl.read_parquet(str(RAW_VAL/"impressions/*.parquet"),columns=["user_id","timestamp"])
    known = val["user_id"].filter(val["user_id"]>0).unique()
    first = (pl.scan_parquet(files).select("user_id","timestamp","feed_id").filter((pl.col("user_id")>0)
             & ~pl.col("user_id").is_in(known.implode())).sort("timestamp","feed_id")
             .unique("user_id",keep="first").collect())
    assert first["timestamp"].max()<val["timestamp"].min()
    # A single slate per buyer makes repeated pair evidence independent of returning sessions.
    keep = first["feed_id"]
    all_items,all_cells,all_rows = [],[],[]
    fcount=0
    gcount=0
    for path in files:
        df = pl.read_parquet(path,columns=["feed_id","item_id","f2"]).filter(pl.col("feed_id").is_in(keep.implode()))
        n = df["item_id"].list.len().to_numpy()
        row = np.repeat(np.arange(len(df),dtype=np.int32),n)
        value = df["f2"].explode().to_numpy()
        item = df["item_id"].explode().to_numpy()
        use=(item>0) & (value>np.float32(.015625)) & (value<np.float32(.984375))
        row,value,item = row[use],value[use],item[use]
        key = (row.astype(np.uint64)<<32) | value.view(np.uint32)
        cells,inv = np.unique(key,return_inverse=True)
        all_items.append(item)
        all_cells.append(inv.astype(np.int32)+gcount)
        all_rows.append(row+fcount)
        gcount+=len(cells)
        fcount+=len(df)
    print("Grouped",fcount,gcount,sum(map(len,all_items)),flush=True)
    assert len(first)==fcount
    return np.concatenate(all_items),np.concatenate(all_cells),np.concatenate(all_rows),gcount,fcount


def cores(item,cell,row,gcount,fcount,save_graph=False):
    degree=np.bincount(item)
    lower=np.partition(degree,-HEAD)[-HEAD]
    head=np.flatnonzero(degree>lower)
    head=np.sort(np.r_[head,np.flatnonzero(degree==lower)[:HEAD-len(head)]])
    index=np.full(len(degree),-1,np.int32)
    index[head]=np.arange(len(head))
    col=index[item]
    valid=col>=0
    B=incidence(cell[valid],col[valid],(gcount,HEAD))
    F=incidence(row[valid],col[valid],(fcount,HEAD))
    bt,ft=B.T.tocsr(),F.T.tocsr()
    dest,source,support=[],[],[]
    # Three buyers must independently agree. Check all joint observations of both
    # listings with an interior measurement, including the ones where values differed.
    for a in range(0,HEAD,384):
        C=(bt[a:a+384]@B).tocoo()
        rep=(C.data>=3)&(C.col>a+C.row)
        left,right,agree=C.row[rep],C.col[rep],C.data[rep]
        total=(ft[a:a+384]@F).tocsr()
        both=np.asarray(total[left,right]).ravel()
        use=(agree>=.99*both)
        dest.append(right[use]);source.append(left[use]+a)
        support.append(agree[use])
    l,r=np.concatenate(source),np.concatenate(dest)
    graph=incidence(np.r_[l,r],np.r_[r,l],(HEAD,HEAD))
    # Requiring a triangle filters isolated mistaken bridges between two established components.
    triangles=[]
    for a in range(0,HEAD,384):
        block=graph[a:a+384]
        triangle=block.multiply(block@graph).tocoo()
        triangles.append((a+triangle.row,triangle.col))
    l2=np.concatenate([p[0] for p in triangles])
    r2=np.concatenate([p[1] for p in triangles])
    adj=incidence(l2,r2,(HEAD,HEAD))
    if save_graph:
        weight=csr_matrix((np.concatenate(support),(l,r)),shape=(HEAD,HEAD))
        strong=triu(adj.multiply(weight),k=1).tocoo()
        order=np.lexsort((strong.col,strong.row,-strong.data))
        np.column_stack((strong.row[order],strong.col[order])).astype(np.int32).tofile(WORK/"edges.bin")
        # Each record is (head index, source feed, value-bucket number).
        np.column_stack((col[valid],row[valid],cell[valid])).astype(np.int32).tofile(WORK/"observed.bin")
    nc,labels=connected_components(adj,directed=False)
    size=np.bincount(labels,minlength=nc)
    keep=np.flatnonzero(size>=4)
    gid=np.zeros(nc,np.int32)
    gid[keep]=np.arange(len(keep),dtype=np.int32)+1
    groups=gid[labels]
    record={"head":HEAD,"min_occurrences":int(lower),"edges":len(l),"edges_in_triangle":int(adj.nnz//2),
            "core_groups":len(keep),"core_items":int((groups>0).sum()),
            "largest_core_groups":np.sort(size[keep])[-15:][::-1].tolist()}
    print(record,flush=True)
    return head,groups,len(degree),record


def majority(keys,votes,width,minimum,purity):
    # CSR sorting collapses repeat votes. The winner must have enough independent
    # support and exceed the purity threshold, so there can be only one winner per key.
    kmax=int(votes.max())+1
    m=coo_matrix((np.ones(len(keys),np.float32),(keys,votes)),shape=(width,kmax)).tocsr()
    total=np.zeros(width,np.int32)
    active=np.flatnonzero(np.diff(m.indptr))
    ix=m.indptr[active]
    total[active]=np.add.reduceat(m.data,ix).astype(np.int32)
    maximum=np.maximum.reduceat(m.data,ix)
    row=np.repeat(active,np.diff(m.indptr)[active])
    accept=(m.data>=minimum)&(m.data>=purity*total[row])
    labels=np.zeros(width,np.int32)
    labels[row[accept]]=m.indices[accept]
    confidence=np.zeros(width,np.float32)
    confidence[active]=maximum/total[active]
    return labels,confidence


def extend(item,cell,head,groups,width,gcount):
    lookup=np.zeros(width,np.int32)
    lookup[head]=groups
    tagged=lookup[item]
    use=tagged>0
    cell_gid,_=majority(cell[use],tagged[use],gcount,minimum=2,purity=.85)
    cell_vote=cell_gid[cell]
    good=cell_vote>0
    # Count one buyer once for each listing in the same f2 bucket.
    fingerprint=(item[good].astype(np.uint64)<<32)|cell[good].astype(np.uint32)
    unique=np.unique(fingerprint)
    x=(unique>>32).astype(np.int32)
    y=cell_gid[(unique&np.uint64(0xffffffff)).astype(np.int32)]
    ids,inv=np.unique(x,return_inverse=True)
    label,conf=majority(inv,y,len(ids),minimum=1,purity=.80)
    core=lookup[ids]>0
    label[core]=lookup[ids[core]]
    conf[core]=1
    keep=label>0
    missing=np.setdiff1d(head[groups>0],ids[keep],assume_unique=True)
    ids=np.r_[ids[keep],missing]
    groups=np.r_[label[keep],lookup[missing]]
    conf=np.r_[conf[keep],np.ones(len(missing),np.float32)]
    ix=np.argsort(ids)
    arrays=dict(ids=ids[ix],group=groups[ix],confidence=conf[ix])
    summary={"supported_cells":int((cell_gid>0).sum()),"labeled_items":len(ids),
             "supported_unique_item_cell_pairs":len(unique)}
    return arrays,summary


def main():
    WORK.mkdir(exist_ok=True)
    item,cell,row,gcount,fcount=prepare()
    head,groups,width,record=cores(item,cell,row,gcount,fcount)
    arrays,extended=extend(item,cell,head,groups,width,gcount)
    np.savez(WORK/"ids.partial.npz",**arrays)
    (WORK/"ids.partial.npz").replace(WORK/"ids.npz")
    record.update({"train_feeds":fcount,"interior_entries":len(item),"observed_cells":gcount,**extended})
    (HERE/"build.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__=="__main__":
    main()
