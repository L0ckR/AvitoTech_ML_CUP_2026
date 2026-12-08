"""Recompute exact historical basket co-occurrences with every eligible donor in the common 20% panel."""
import json

import numpy as np
from avito_ranker.data.flatten import read_feeds, read_flat
from scipy.sparse import csr_matrix

from ..dec04_signal.collaborative import roster
from ..fdx_pilot.train import write_array
from .features import MAX_HISTORY,NATIVE,OUT,collect,infer,sha


def build():
    tab,all_ids=roster()
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        full=p["roster"]
    q=np.unique(np.r_[read_flat("val","cand_item_id"),read_flat("test","cand_item_id")])
    lookup=np.full(q[-1]+1,-1,"i4")
    lookup[q]=np.arange(len(q),dtype="i4")
    if len(full)!=630241 or len(all_ids)!=596680 or not np.isin(all_ids,full).all():
        raise ValueError("Unexpected common training panel")
    users=tab["user_id"].to_numpy()
    excluded=np.concatenate([read_feeds(s)["user_id"].to_numpy() for s in ("val","test")])
    if np.isin(users[all_ids],excluded[excluded>0]).any():
        raise ValueError("Evaluation buyer entered the history bank")
    if tab["timestamp"].to_numpy()[all_ids].max()>=min(read_feeds(s)["timestamp"].min() for s in ("val","test")):
        raise ValueError("Evaluation occurs before some donor histories")
    ho,h=tab["hist_off"].to_numpy(),tab["H"].to_numpy()
    items=read_flat("train","hist_item_id")
    row_parts=[]; col_parts=[]
    for start in range(0,len(all_ids),16384):
        donors=all_ids[start:start+16384]
        b=np.sort(collect(donors,ho,h,items,lookup),axis=1)
        first=(b>=0) & np.column_stack((np.ones(len(b),bool),np.diff(b,axis=1)!=0))
        row,col=np.nonzero(first)
        row_parts.append(b[row,col])
        col_parts.append((start+row).astype("i4"))
    row,col=np.concatenate(row_parts),np.concatenate(col_parts)
    matrix=csr_matrix((np.ones(len(row),dtype="f4"),(row,col)),shape=(len(q),len(all_ids)))
    if matrix.data.max()!=1:
        raise ValueError("Duplicate voter in a donor listing")
    meta={"common_sha":sha(full),"source_available":len(all_ids),"max_history":MAX_HISTORY,
          "source_sha":sha(all_ids),"query_ids":len(q),"unique_buyer_item_edges":int(matrix.nnz),
          "unique_query_items":int(np.count_nonzero(np.diff(matrix.indptr)))}
    return q,matrix,meta


def run():
    dest=OUT/"all-donors"
    dest.mkdir(exist_ok=True,parents=True)
    q,matrix,meta=build()
    print(meta,flush=True)
    for split in ("val","test"):
        value,meta[split]=infer(split,q,matrix)
        write_array(dest/f"all-{split}.npy",value)
        print(split,meta[split],flush=True)
    (dest/"features.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    run()
