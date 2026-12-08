"""Create compact common coordinates and label-free historical audience contexts."""
import json
import os
from pathlib import Path

import numpy as np
from ..sequential_transducer.data import ROOT, vectors
from ..exact_covisits.coexposure_contrast.bank import WORK as BANK, QUERY

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-audience-likelihood")
DIM=32
CUT=1789603200


def unit(x):
    x=x.astype("f4")
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)


def basis(x):
    x=unit(x[np.any(x,axis=1)])
    mu=x.mean(0,dtype="f8")
    cov=np.cov(x,rowvar=False)
    lam,axes=np.linalg.eigh(cov)
    ix=np.argsort(lam)[::-1][:DIM]
    # A ridge softens very small directions.
    return mu.astype("f4"), (axes[:,ix]/np.sqrt(lam[ix]+lam[ix].mean()*.1)).astype("f4")


def project(x,mu,axes):
    scaled=unit((unit(x)-mu)@axes)
    scaled[~np.any(x,axis=1)]=0
    return np.rint(scaled*127).clip(-127,127).astype("i1")


def onefile(path,name):
    return np.load(path/(name+".npy"),mmap_mode="r")


def raw_dir(split):
    return sorted((ROOT/split).glob("[0-9][0-9][0-9]"))


def main():
    WORK.mkdir(exist_ok=True)
    rng=np.random.default_rng(410289)
    ids=onefile(BANK,"source-feed")
    docmap=np.full(int(ids.max())+1,-1,"i4")
    docmap[ids]=np.arange(len(ids),dtype="i4")
    np.save(WORK/"docmap.npy",docmap)
    users=np.zeros((len(ids),128),"i1")
    present=np.zeros(len(ids),bool)
    samples=[]
    for path in raw_dir("train"):
        f=onefile(path,"feed")
        docs=docmap[np.minimum(f,len(docmap)-1)]
        ix=np.flatnonzero((docs>=0)&(f<len(docmap)))
        dt=onefile(path,"timestamp")
        np.testing.assert_array_equal(onefile(BANK,"source-timestamp")[docs[ix]],dt[ix])
        users[docs[ix]]=onefile(path,"user")[ix]
        present[docs[ix]]=True
        elig=ix[dt[ix]<CUT]
        s=rng.choice(elig,min(256,len(elig)),replace=False)
        h=onefile(path,"hidx")[s]
        lengths=onefile(path,"hlen")[s]
        j=(rng.random(len(s))*np.maximum(lengths,1)).astype("i4")
        v=h[np.arange(len(s)),j]
        samples.append(v[(lengths>0)&(v>=0)])
    assert present.all()
    eligible=np.flatnonzero(onefile(BANK,"source-timestamp")<CUT)
    um,ua=basis(users[rng.choice(eligible,160000,replace=False)])
    emb=vectors("train")
    item_sample=np.concatenate(samples)
    im,ia=basis(emb[item_sample])
    np.savez(WORK/"pca.npz",um=um,ua=ua,im=im,ia=ia)
    def transform(name,input_,mu,axes):
        path=WORK/(name+"-writing.npy")
        out=np.lib.format.open_memmap(path,mode="w+",dtype="i1",shape=(len(input_),DIM))
        for a in range(0,len(input_),65536):
            w=slice(a,a+65536)
            out[w]=project(input_[w],mu,axes)
        out.flush()
        os.replace(path,WORK/(name+".npy"))
        print(name,len(input_),flush=True)
    transform("donor-vector",users,um,ua)
    for split in ("val","train"):
        transform(split+"-item",emb if split=="train" else vectors(split),im,ia)
    print(json.dumps(dict(people=len(ids), item_fit_events=len(item_sample),user_pc_samples=160000)),flush=True)


if __name__=="__main__":
    main()
