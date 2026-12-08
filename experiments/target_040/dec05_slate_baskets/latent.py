"""Smooth within-slate historical co-engagement using an item-by-buyer factorization."""
import json

import numpy as np
from avito_ranker.data.flatten import read_flat,read_feeds
from sklearn.utils.extmath import randomized_svd

from ..fdx_pilot.train import write_array
from .features import NATIVE,OUT
from .full import build

DEST=OUT/"latent"
DIM=32


def inputs():
    q,matrix,meta=build()
    counts=np.diff(matrix.indptr)
    col_n=np.bincount(matrix.indices,minlength=matrix.shape[1])
    weight=(col_n.clip(min=1)**-.5).astype("f4")
    matrix.data*=weight[matrix.indices]
    mat=matrix[counts>0].multiply((counts[counts>0]+4.).astype("f4")[:,None]**-.25).tocsr()
    u,s,_=randomized_svd(mat,n_components=DIM,n_oversamples=8,n_iter=2,random_state=85273)
    emb=np.zeros((len(q),DIM),"f4")
    emb[counts>0]=u*np.sqrt(s)
    emb/=np.maximum(np.linalg.norm(emb,axis=1,keepdims=True),1e-8)
    emb*=np.sqrt(counts/(counts+4.))[:,None]
    cat=np.full(len(q),-1,"i4")
    for split in ("val","test"):
        row=np.searchsorted(q,read_flat(split,"cand_item_id"))
        cat[row]=read_flat(split,"cand_category_id")
    if np.any(cat<0) or not np.isfinite(emb).all():raise ValueError("Invalid learned item factors")
    # Keep category, support bin, and missing-factor status exactly matched in the placebo.
    rng=np.random.default_rng(85511)
    strata=np.digitize(counts,[0,1,2,4,8,16,32,64,128,256],right=True)
    order=np.lexsort((np.arange(len(q)),strata,cat))
    perm=np.lexsort((rng.random(len(q)),strata,cat))
    null=emb.copy();null[order]=emb[perm]
    assert np.array_equal(counts==0,np.linalg.norm(null,axis=1)==0)
    meta.update(rank=DIM,svd_seed=85273,singular_values=s.tolist(),placebo_seed=85511)
    return q,counts,emb,null,meta


def infer(split,q,counts,emb):
    n=read_feeds(split)["M"].to_numpy()
    idx=np.searchsorted(q,read_flat(split,"cand_item_id"))
    cat=read_flat(split,"cand_category_id")
    base=np.load(NATIVE/f"distilled/exam-student/source-{split}.npy")
    out=np.zeros((len(idx),7),"f4");out[:,0]=np.log1p(counts[idx])
    for s,m in zip(n.cumsum()-n,n,strict=True):
        sl=slice(s,s+m)
        a=emb[idx[sl]]
        square=np.sum(a*a,axis=1)
        p=np.exp(base[sl]-base[sl].max());p/=p.sum()
        _,g=np.unique(cat[sl],return_inverse=True)
        same_mass=np.bincount(g,weights=p)[g]
        per_cat=np.zeros((g.max()+1,DIM),"f4")
        np.add.at(per_cat,g,p[:,None]*a)
        whole=a.T@p
        same_dot=np.sum(a*per_cat[g],axis=1)
        out[sl,1]=(a@a.sum(0)-square)/max(m-1,1)
        out[sl,2]=(a@whole-p*square)/(1.-p).clip(min=1e-6)
        out[sl,3]=(a@whole-same_dot)/(1.-same_mass).clip(min=1e-6)
        out[sl,4]=(same_dot-p*square)/(same_mass-p).clip(min=1e-6)
        best=np.argsort(-base[sl],kind="stable")[:8]
        sim=a@a[best].T
        sim[best,np.arange(len(best))]=-2
        out[sl,5]=sim.max(1).clip(min=0)
        sim[g[:,None]==g[best]]= -2
        out[sl,6]=sim.max(1).clip(min=0)
    if not np.isfinite(out).all():raise ValueError("Nonfinite latent slate features")
    return out


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    q,counts,actual,null,meta=inputs()
    print("Factorized",meta,flush=True)
    for name,e in (("latent",actual),("latent_placebo",null)):
        for split in ("val","test"):
            value=infer(split,q,counts,e)
            write_array(DEST/f"{name}-{split}.npy",value)
            print(name,split,flush=True)
    (DEST/"features.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
