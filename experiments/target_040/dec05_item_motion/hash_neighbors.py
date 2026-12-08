"""Screen cross-listing reuse of historic item embeddings before fitting a ranking feature."""
import json

import numba as nb
import numpy as np
from avito_ranker.data.flatten import read_feeds,read_flat,read_item_embeddings

from .catalog import CAT,OUT


@nb.njit
def fingerprints(bank,rows,signs):
    a=np.empty(len(rows),np.uint64)
    for i,idx in enumerate(rows):
        x=np.uint64(0x243f6a8885a308d3)
        if idx<0:
            a[i]=0
            continue
        nonzero=False
        for j in range(0,128,8):
            part=np.uint64(0)
            for k in range(8):
                v=bank[idx,j+k]
                nonzero|=v!=0
                code=np.uint64(v>0) if signs else np.uint64(np.uint8(v))
                part=(part<<np.uint64(8))|code
            x=(x^part)*np.uint64(0x9e3779b185ebca87)
            x=x^(x>>np.uint64(27))
        a[i]=x if nonzero else 0
    return a


def main():
    train=read_item_embeddings("train")
    item=np.load(CAT/"item-ids.npy",mmap_mode="r")
    emb=np.load(OUT/"train-index.npy",mmap_mode="r")
    if len(emb)!=len(item):raise ValueError("Invalid source catalog")
    rec={"source":"latest known embedding for each listing in the 596680-buyer-disjoint-snapshot catalog","coverage":{}}
    for name in ("bytes","signs"):
        signs=name=="signs"
        hs=fingerprints(train,emb,signs)
        order=np.argsort(hs,kind="stable")
        skey=hs[order]
        result={}
        for s in ("val","test"):
            bank=read_item_embeddings(s)
            qrow=read_flat(s,"cand_emb_idx")
            qitem=read_flat(s,"cand_item_id")
            q=fingerprints(bank,qrow,signs)
            lo=np.searchsorted(skey,q)
            hi=np.searchsorted(skey,q,side="right")
            # Within a hash bin the stable sort keeps increasing source ID order.
            anykey=(q!=0)&(lo<hi)
            first=order[lo.clip(max=len(order)-1)]
            last=order[(hi-1).clip(min=0)]
            pick=np.where(item[first]!=qitem,first,last)
            use=anykey&(item[pick]!=qitem)
            ok=np.flatnonzero(use)
            cos=[]
            for j in range(0,len(ok),4096):
                ix=ok[j:j+4096]
                a=bank[qrow[ix]].astype("f4")
                b=train[emb[pick[ix]]].astype("f4")
                eq=(a>0)==(b>0) if signs else a==b
                if not eq.all():raise ValueError("Embedding fingerprint collision")
                cos.append(np.sum(a*b,1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)).clip(min=1))
            n=read_feeds(s)["M"].to_numpy()
            covered=np.add.reduceat(use.astype("i4"),n.cumsum()-n)>0
            stats={"rows":len(q),"any_hash":int(anykey.sum()),"different_item":len(ok),"feeds_with_different_item":int(covered.sum()),
                   "median_cosine":float(np.median(np.concatenate(cos))) if cos else None}
            if s=="val":stats["positive_rows_with_different_item"]=int(read_flat("val","cand_target")[ok].sum())
            result[s]=stats
        rec["coverage"][name]=result
        print(name,result,flush=True)
    (OUT/"hash-coverage.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
