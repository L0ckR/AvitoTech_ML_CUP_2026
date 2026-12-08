"""Transfer historical clicks across different listing IDs only for nearly identical two-tower vectors."""
import json

import numba as nb
import numpy as np
from avito_ranker.data.flatten import read_feeds,read_flat,read_item_embeddings,rows_of_feeds

from ..dec04_readout.ridge import score,zscore
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import STUDENT
from ..dec05_student_stale_category.infer import OUT as STALE
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .catalog import CAT,OUT

DEST=OUT/"near-clones"
CAP=512
SEED=95123


def build_response():
    if (DEST/"response.npz").exists():return
    src=np.load(CAT/"source-feed-indices.npy")
    offset=np.load(CAT/"source-offsets.npy")
    inv=np.load(CAT/"source-item.npy",mmap_mode="r")
    emb=np.load(OUT/"train-index.npy",mmap_mode="r")
    tab=read_feeds("train")[src]
    n,co,u,f=(tab[k].to_numpy() for k in ("M","cand_off","user_id","feed_id"))
    np.testing.assert_array_equal(n,np.diff(offset))
    if len(src)!=596680:raise ValueError("Unexpected source bank")
    y,pos,idx,cat=(read_flat("train",k) for k in ("cand_target","cand_pos","cand_emb_idx","cand_category_id"))
    fold=np.where(u>0,u,-1-f.astype("i8"))%2
    sizes=[12,25,50,80,120,190,250]
    slots=[0,1,2,3,5,8,12,18,26,37,52,73,101,142,199,259]
    table=np.zeros((2,8*17*4*64,2),"f8")
    count=np.zeros(len(emb),"i4");hits=np.zeros(len(emb),"i4");expect=np.zeros(len(emb),"f4")
    category=np.full(len(emb),-1,"i2")
    for pass_no in (0,1):
        if pass_no:
            rate=(table[:,:,1].sum(1)+1)/(table[:,:,0].sum(1)+100)
            ctr=(table[:,:,1]+40*rate[:,None])/(table[:,:,0]+40)
        for j in range(0,len(n),2048):
            sl=slice(j,j+2048);m=n[sl];local=m.cumsum()-m
            rr=rows_of_feeds(co[sl],m)
            groups=np.repeat(np.arange(len(m)),m)
            loc=np.digitize(pos[rr],slots,right=True)
            end=np.maximum.reduceat(pos[rr],local)[groups]
            gap=np.digitize(end-pos[rr],[0,2,8],right=True)
            cs=cat[rr].astype("i4")
            key=(((np.digitize(m,sizes)[groups]*17+loc)*4+gap)*64+cs).astype("i4")
            if cs.min()<0 or cs.max()>=64:raise ValueError("Unexpected category")
            ff=fold[sl][groups]
            yy=y[rr]
            if pass_no==0:
                for k in (0,1):
                    mask=ff==k
                    table[k,:,0]+=np.bincount(key[mask],minlength=table.shape[1])
                    table[k,:,1]+=np.bincount(key[mask],weights=yy[mask],minlength=table.shape[1])
            else:
                dest=inv[offset[j]:offset[min(j+2048,len(n))]]
                keep=(idx[rr]>=0)&(idx[rr]==emb[dest])
                di=dest[keep]
                category[di]=cs[keep]
                np.add.at(count,di,1)
                np.add.at(hits,di,yy[keep])
                np.add.at(expect,di,ctr[1-ff[keep],key[keep]])
    np.savez(DEST/"response.npz",count=count,hits=hits,expected=expect,category=category)
    print("historical exposures",count.sum(),hits.sum(),flush=True)


@nb.njit
def codes(bank,ix):
    a=np.zeros((len(ix),2),np.uint64)
    good=np.zeros(len(ix),np.bool_)
    for i,r in enumerate(ix):
        if r<0:continue
        for side in range(2):
            code=np.uint64(0)
            for j in range(64):
                v=bank[r,64*side+j]
                good[i]|=v!=0
                code=(code<<np.uint64(1))|np.uint64(v>0)
            a[i,side]=code
    return a,good


@nb.njit
def matches(hs,hq,good,sortedkeys,orders,ids,ix,query_id,query_ix,category,qcat,trainbank,qbank,count,hits,expect):
    out=np.zeros((len(query_id),4),np.float32)
    for i in range(len(query_id)):
        if not good[i]:continue
        for side in (0,1):
            key=hq[i,side]
            lo=np.searchsorted(sortedkeys[side],key)
            hi=np.searchsorted(sortedkeys[side],key,side="right")
            if hi-lo>CAP:continue
            for j in range(lo,hi):
                src=orders[side,j]
                if ids[src]==query_id[i] or category[src]!=qcat[i] or count[src]==0:continue
                xa=hs[src,1-side]^hq[i,1-side]
                if xa and xa&(xa-np.uint64(1)):continue
                if side==1 and xa==0:
                    # The exact sign match has already been counted by its first half,
                    # unless the oversized first bucket was deliberately skipped.
                    k=hq[i,0]
                    if np.searchsorted(sortedkeys[0],k,side="right")-np.searchsorted(sortedkeys[0],k)<=CAP:continue
                a=trainbank[ix[src]].astype(np.float32)
                b=qbank[query_ix[i]].astype(np.float32)
                cos=np.sum(a*b)/max(1.,np.sqrt(np.sum(a*a)*np.sum(b*b)))
                if cos<.99:continue
                out[i,0]+=1
                out[i,1]+=count[src]
                out[i,2]+=hits[src]
                out[i,3]+=expect[src]
    return out


def features():
    if all((DEST/f"{s}.npy").exists() for s in ("val","test")):return
    bank=read_item_embeddings("train")
    ids=np.load(CAT/"item-ids.npy",mmap_mode="r")
    ix=np.load(OUT/"train-index.npy",mmap_mode="r")
    with np.load(DEST/"response.npz") as p:
        count,hits,expect,cat=(p[k] for k in ("count","hits","expected","category"))
    hs,good=codes(bank,ix)
    valid=np.flatnonzero(good).astype("i4")
    orders=np.stack([valid[np.argsort(hs[valid,k],kind="stable")] for k in (0,1)])
    keys=np.stack([hs[orders[k],k] for k in (0,1)])
    for s in ("val","test"):
        qbank=read_item_embeddings(s)
        qi=read_flat(s,"cand_item_id")
        qc=read_flat(s,"cand_category_id")
        qx=read_flat(s,"cand_emb_idx")
        hq,ok=codes(qbank,qx)
        x=matches(hs,hq,ok,keys,orders,ids,ix,qi,qx,cat,qc,bank,qbank,count,hits,expect)
        write_array(DEST/f"{s}.npy",x)
        print(s,"covered",int(np.sum(x[:,0]>0)),flush=True)


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    build_response()
    features()
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    receipt=json.loads((STALE/"stochastic.json").read_text())
    rep={"source":596680,"cosine_minimum":.99,"max_sign_bit_distance":1,"max_bucket":CAP,"prior_pseudoclicks":4,
         "scope":"different listing ID, same category, same donor embedding at exposure time; buyer-fold-corrected historical slot CTR"}
    for s,tab in (("val",v),("test",t)):
        n=tab["M"].to_numpy()
        x=np.load(DEST/f"{s}.npy")
        take=x[:,0]>0
        d=np.log((x[:,2]+4)/(x[:,3]+4)).clip(-.75,.75)
        ids=read_flat(s,"cand_item_id")
        ix=read_flat(s,"cand_emb_idx")
        cat=read_flat(s,"cand_category_id")
        sel=np.flatnonzero(take)
        unique,first,inv=np.unique(np.column_stack((ids[sel],ix[sel],cat[sel])),axis=0,return_index=True,return_inverse=True)
        inv=inv.ravel(); orig=sel[first]
        # A query listing and vector get the same placebo across repeated slates.
        key=np.column_stack((cat[orig],np.digitize(x[orig,1],[1,2,4,8,16,32,64,256]),np.digitize(x[orig,3],[.03,.1,.3,1,3,10])))
        rng=np.random.default_rng(SEED)
        order=np.lexsort((np.arange(len(orig)),*key.T)); perm=np.lexsort((rng.random(len(orig)),*key.T))
        null=np.zeros(len(orig),"f4");null[order]=d[orig[perm]]
        control=np.zeros_like(d);control[sel]=null[inv]
        raw=np.load(STUDENT/f"source-{s}.npy")
        rep[s+"_coverage"]={"rows":int(take.sum()),"feeds":int((np.add.reduceat(take.astype("i4"),n.cumsum()-n)>0).sum()),
                            "unique_vectors_and_ids":len(orig),"maximum_donors":float(x[:,0].max())}
        if s=="val":rep[s+"_coverage"]["clicked"]=int(y[take].sum())
        for mode in (("oof","temporal") if s=="val" else ("test",)):
            inc=np.load(STALE/f"stochastic-skip-{mode}.npy")
            vals={"student":raw,"actual":raw+d,"permuted":raw+control,"incumbent":inc,
                  "fixed":inc+.125*(zscore(raw+d,n)-zscore(raw,n))}
            if s=="test":
                rep["submission"]=blend.serialize_submission(DEST/"submission.parquet",vals["fixed"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            per={k:score(n,y,b)[mask] for k,b in vals.items()}
            met={}
            for k,b in vals.items():
                org,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(per[k].mean(),org["held"],rtol=0.,atol=2e-10)
                met[k]=org["held"]
            np.testing.assert_allclose(met["incumbent"],receipt["metrics"][mode]["skip"]["wave"],rtol=0.,atol=2e-10)
            for a,b in (("actual","permuted"),("actual","student"),("fixed","incumbent")):met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rep[mode]=met
            rep["organizer"]=sig
    (DEST/"results.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"]["fixed"],rep["temporal"]["fixed"],flush=True)


if __name__=="__main__":main()
