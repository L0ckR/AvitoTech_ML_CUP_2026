"""Buyer-segment posterior directions from actual earlier positive/skipped pairs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from ..sequential_transducer import data as slates
from ..retrieved_history_ranker.popularity_light import exposure

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-rare-buyer-directions")
PAIRS = Path("/tmp/avito-supervised-item-identity")
PROTOCOL = "3ff34d69dd8d8dbeccab055ab9dd5372744feb5cb551704c90b70f7696e94642"
K = 64
C = 54
SEED = 181302
CHUNK = 16384


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def freeze(path,obj):
    data=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if path.exists() and path.read_text()!=data:
        raise ValueError(f"Unequal prior receipt {path}")
    if not path.exists():
        tmp=path.with_suffix(".partial.json");tmp.write_text(data);os.replace(tmp,path)


def norm(v):
    v=np.asarray(v,dtype="f4")
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-20)


def blocks(rows):
    for lo in range(0,len(rows),CHUNK):
        yield rows[lo:lo+CHUNK]


def one_per_buyer_category(rows,a):
    ctx=a["ctx"][rows]
    rows=rows[(a["pidx"][rows]>=0)&(a["nidx"][rows]>=0)&(a["uid"][ctx]>0)&a['user_ok'][ctx]]
    ctx=a["ctx"][rows]
    uid=a["uid"][ctx]
    cat=a["cat"][rows]
    h=np.random.default_rng(SEED).permutation(len(rows)).astype("i4")
    order=np.lexsort((h,a["time"][ctx],cat,uid))
    idx=order[np.r_[True,(uid[order][1:]!=uid[order][:-1])|(cat[order][1:]!=cat[order][:-1])]]
    return np.sort(rows[idx])


def cluster(samples,centres):
    return np.argmax(norm(samples)@centres.T,axis=1)


def centroid_fit(x):
    rng=np.random.default_rng(SEED)
    centres=x[rng.choice(len(x),K,replace=False)].copy()
    for _ in range(10):
        groups=np.argmax(x@centres.T,axis=1)
        means=np.zeros_like(centres)
        np.add.at(means,groups,x)
        has=np.any(means!=0,axis=1)
        centres[has]=norm(means[has])
    return centres


def signs(rows,a):
    return (a["ipos"][rows]>a["ineg"][rows]).astype("i4")


def get_data():
    names=("ctx","uid","user","time","cat","pidx","nidx","ipos","ineg")
    a={k:np.load(PAIRS/f"{k}.npy",mmap_mode="r") for k in names}
    metadata=json.loads((PAIRS/"dataset.json").read_text())
    assert sha(PAIRS/"dataset.json")==sha(HERE.parent/"supervised_item_identity"/"dataset.json")
    for k in names:
        if sha(PAIRS/f"{k}.npy")!=metadata["files"][k]["sha256"]:
            raise ValueError(f"Source field changed: {k}")
    a["user_ok"]=np.concatenate([np.any(a["user"][j:j+CHUNK]!=0,axis=1) for j in range(0,len(a["user"]),CHUNK)])
    return a


def deltas(bank, rows, a):
    return norm(bank[a["pidx"][rows]])-norm(bank[a["nidx"][rows]])


def latent_fit(rows,a,bank):
    ctx=a["ctx"][rows]; cat=a["cat"][rows].astype("i4"); side=signs(rows,a)
    uid=a["uid"][ctx]
    _,first=np.unique(uid,return_index=True)
    rng=np.random.default_rng(SEED)
    chosen=rng.choice(first,min(65536,len(first)),replace=False)
    centres=centroid_fit(norm(a["user"][ctx[chosen]]))
    personal=np.concatenate([cluster(a["user"][b],centres) for b in blocks(ctx)])
    # Assign whole buyers, including all their categories, to one independent half.
    unique,inv=np.unique(uid,return_inverse=True)
    folds=np.random.default_rng(SEED+1).integers(0,2,size=len(unique),dtype="i4")[inv]
    strata=(cat*2+side)*2+folds
    sham=personal.copy()
    for cell in np.unique(strata):
        sel=np.flatnonzero(strata==cell)
        sham[sel]=rng.permutation(personal[sel])
    shape=(C,K,2,2)
    sufficient=[]
    idx=np.arange(len(rows))
    for groups in (personal,sham):
        code=((cat*K+groups)*2+side)*2+folds
        count=np.bincount(code,minlength=np.prod(shape)).reshape(shape)
        sufficient.append((code,count,np.zeros((*shape,128),"f8"),np.zeros(shape,"f8")))
    for b in blocks(idx):
        d=deltas(bank,rows[b],a)
        norms=np.einsum("ij,ij->i",d,d,dtype="f8")
        for code,count,total,squares in sufficient:
            vals=code[b]
            o=np.argsort(vals,kind="stable")
            start=np.r_[0,np.flatnonzero(np.diff(vals[o]))+1]
            cells=vals[o][start]
            total.reshape(-1,128)[cells]+=np.add.reduceat(d[o],start,axis=0,dtype="f8")
            squares.reshape(-1)[cells]+=np.add.reduceat(norms[o],start)
    cnt=sufficient[0][1]
    assert np.array_equal(cnt,sufficient[1][1])
    def balanced(total,n,segaxis):
        n=np.maximum(n,1)
        return (total/n[...,None]).mean(axis=segaxis)
    # Category baseline recomputed in the same half and with the same two sides.
    def residual(total,n):
        return balanced(total,n,2)-balanced(total.sum(1),n.sum(1),1)[:,None]
    true=sufficient[0]; n=cnt.sum(3)
    splits=residual(true[2],cnt)  # [category,segment,fold,feature]
    recurring=(splits[:,:,0]*splits[:,:,1]).sum(-1)
    stable=(cnt>=2).all(axis=(2,3))
    tau=np.maximum(0,(recurring*stable).sum(1)/np.maximum(stable.sum(1),1))
    total=true[2].sum(3)
    # Unbiased trace of the within-side sample covariance.
    var=np.maximum(0,true[3].sum(3)-(total*total).sum(-1)/np.maximum(n,1))/np.maximum(n-1,1)
    noise=.25*(var/np.maximum(n,1)).sum(2)
    shrink=np.divide(tau[:,None],tau[:,None]+noise,out=np.zeros_like(noise),where=(noise+tau[:,None])>0)
    shrink[(n<2).any(2)]=0
    out={}
    for name,(_,_,t,_) in zip(("real","sham"),sufficient,strict=True):
        out[name]=(residual(t.sum(3),n)*shrink[...,None]).astype("f4")
    out['base']=balanced(total.sum(1),n.sum(1),1).astype("f4")
    out['centres']=centres
    return out,dict(centroid_training_buyers=len(chosen),fit_pairs=len(rows),buyers=len(unique),supported_cells=int((shrink>0).sum()),
                    supported_categories=int((tau>0).sum()),mean_positive_shrink=float(shrink[shrink>0].mean()),
                    changed_segment_pairs=int((sham!=personal).sum()),minmax_tau2=[float(tau.min()),float(tau.max())])


def source_hold(rows,a,bank,weights):
    compare={k:[] for k in ("base","real","sham","base_real","base_sham")}
    for b in blocks(rows):
        d=deltas(bank,b,a)
        c=a["cat"][b]; g=cluster(a["user"][a["ctx"][b]],weights["centres"])
        scores={}
        for k in ("base","real","sham"):
            direction=weights[k][c] if k=="base" else weights[k][c,g]
            scores[k]=np.einsum("ij,ij->i",direction,d)
        scores.update(base_real=scores["base"]+scores["real"],base_sham=scores["base"]+scores["sham"])
        for k,v in scores.items():
            compare[k].append(np.sign(v).astype("i1"))
    arrays={k:np.concatenate(v) for k,v in compare.items()}
    return {k:float(.5+.5*v.mean()) for k,v in arrays.items()} | dict(pairs=len(rows),ties_real=int((arrays["real"]==0).sum()))


def fit():
    assert sha(HERE/"protocol.md")==PROTOCOL
    WORK.mkdir(exist_ok=True,parents=True)
    a=get_data()
    early=one_per_buyer_category(np.load(PAIRS/"early/fitrows.npy"),a)
    held=one_per_buyer_category(np.load(PAIRS/"holdrows.npy"),a)
    pre=a['ctx'][early];post=a['ctx'][held]
    if (a['time'][pre].max() >= a['time'][post].min()
            or np.intersect1d(a['uid'][pre],a['uid'][post]).size):
        raise ValueError("Source time or buyer leakage")
    bank=slates.vectors('train')
    weights,note=latent_fit(early,a,bank)
    out=WORK/'model.npz'
    np.savez(out,**weights)
    result=dict(source_pair_manifest=sha(PAIRS/"dataset.json"),weights=sha(out),protocol_sha=PROTOCOL,
                train_time_max=int(a['time'][pre].max()),held_time_min=int(a['time'][post].min()),
                source_hold=source_hold(held,a,bank,weights),**note)
    freeze(HERE/"fit.json",result)
    print(result,flush=True)


def predict(split):
    assert sha(HERE/"protocol.md")==PROTOCOL
    path=WORK/'model.npz'
    assert json.loads((HERE/"fit.json").read_text())["weights"]==sha(path)
    with np.load(path) as src: w=dict(src)
    bank=slates.vectors(split)
    frames=[];sum_sham=sum_real=0
    for part in slates.parts(split):
        folder=slates.ROOT/split/f"{part:03d}"
        f,i,idx,cat,uid,user,size=[np.load(folder/(k+".npy"),mmap_mode="r") for k in ("feed","iid","idx","cat","uid","user","size")]
        cat=cat.astype("i4")
        off=np.repeat(np.arange(len(f)),size)
        groups=cluster(user,w['centres'])
        count=exposure.read(split,part)
        known=idx>=0
        # Positive/negative pairs exclude zero-norm embeddings when centering/using the residual.
        x=norm(bank[np.maximum(idx,0)]); known &= np.any(x!=0,axis=1)
        ckey=off*C+cat
        if cat.min()<0 or cat.max()>=C: raise ValueError("Missing category")
        units=len(f)*C
        n=np.bincount(ckey[known],minlength=units)
        active=(count>=1)&(count<=10)&known&(uid[off]>0)&np.any(user!=0,axis=1)[off]&(n[ckey]>=2)
        result={}
        for key in ('real','sham'):
            d=np.einsum('ij,ij->i',x,w[key][cat,groups[off]])
            avg=np.bincount(ckey[known],weights=d[known],minlength=units)/np.maximum(n,1)
            v=np.where(active,d-avg[ckey],0.).astype('f4')
            result[key]=v
        frames.append(pl.DataFrame(dict(feed_id=f[off],item_id=i,active=active,**result)))
        sum_real+=np.count_nonzero(result['real']);sum_sham+=np.count_nonzero(result['sham'])
    src=pl.concat(frames).sort(['feed_id','item_id'])
    if src.select('feed_id','item_id').is_duplicated().any(): raise ValueError("Duplicated source candidates")
    dest=WORK/f"{split}.parquet";src.write_parquet(dest)
    note=dict(split=split,sha=sha(dest),weights=sha(path),rows=len(src),feeds=src['feed_id'].n_unique(),active=int(src['active'].sum()),
              nonzero_real=int(sum_real),nonzero_sham=int(sum_sham),protocol_sha=PROTOCOL)
    freeze(HERE/f"{split}-inputs.json",note)
    print(note,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('fit','val','test'))
    s=p.parse_args().stage
    if s=='fit': fit()
    else: predict(s)
