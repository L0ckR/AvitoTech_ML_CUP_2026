"""Test the history and geometry shared by listings with exactly equal raw values."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.stats import rankdata
from ...market.graph import RAW_VAL,embeddings
from ...personal_matrix.evaluate import BASE
from ...recovered_query.model import lookup
from ....learner.fit import FIT_END,TUNE_END
from research.semantic_ids_20261118.quantize import assign,HERE as SID

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-exact-field-history')
BOUNDS={'f1':(np.float32(1/56),np.float32(55/56)),'f2':(np.float32(1/64),np.float32(63/64))}


def groups(v,field):
    lo,hi=BOUNDS[field]
    keep=(v>lo)&(v<hi)
    _,g=np.unique(v,return_inverse=True)
    g[~keep]=g.max()+1+np.arange((~keep).sum())
    return np.unique(g,return_inverse=True)[1],keep


def shuffle(g,v,keep,cat,rng,near):
    perm=np.arange(len(v))
    key=cat.copy().astype(int)
    if near:
        key=key*4+np.minimum(2,(rankdata(v,method='average')*3/(len(v)+1)).astype(int))
    for k in np.unique(key[keep]):
        idx=np.flatnonzero(keep&(key==k))
        if len(idx)>1:perm[idx]=rng.permutation(idx)
    return g[perm]


def shared(g,a):
    _,grp=np.unique(np.column_stack((g,a)),axis=0,return_inverse=True)
    counts=np.bincount(grp)
    return int((counts*(counts-1)).sum())


def probe(g,attrs,h_ids,q,sims,base,mask):
    n=len(g); size=np.bincount(g); kin=size[g]-1
    support=kin>0
    pairs=int((size*(size-1)).sum()) # ordered sibling pairs
    metrics=dict(pairs=pairs,covered=int(support.sum()),same_category=shared(g,attrs[0]),same_f3=shared(g,attrs[1]),
                 same_sid=shared(g,attrs[2]),same_nearest=0,recent_nearest=0,any_recent_nearest=0)
    features=np.zeros((n,10),dtype=np.float32)
    if not support.any():return features,metrics,support
    coords=np.arange(n);count=np.maximum(1,kin)
    features[:,0]=np.log1p(kin)
    total=np.zeros((len(size),128),np.float32);np.add.at(total,g,q)
    centroid=(total[g]-q)/count[:,None]
    features[:,1]=(centroid*q).sum(1)
    features[:,2]=np.linalg.norm(centroid,axis=1)
    s_rank=np.bincount(g,weights=base)[g]-base
    features[:,3]=s_rank/count
    if sims.shape[1]:
        nearest=sims.argmax(axis=1)
        metrics['same_nearest']=shared(g,nearest)
        mat=np.zeros((len(size),sims.shape[1]),np.float32)
        np.add.at(mat,g,sims)
        other=(mat[g]-sims)/count[:,None]
        h_star=other.argmax(axis=1)
        features[:,4]=other[coords,h_star]
        features[:,5]=sims[coords,h_star]
        features[:,6]=1/np.sqrt(1+h_ids[h_star])
        features[:,7]=nearest==h_star
        features[:,8]=sims[coords,h_star]-sims.max(axis=1)
        features[:,9]=other[:,:min(16,sims.shape[1])].max(axis=1)
        metrics['recent_nearest']=int(((h_ids[h_star]<16)&support).sum())
        metrics['any_recent_nearest']=int(support.sum())
    features[~support]=0
    return features,metrics,support


def main():
    WORK.mkdir(exist_ok=True)
    raw=embeddings(RAW_VAL)
    book=np.load(SID/'codebooks.npz')['first']
    with np.load(BASE) as z:
        dates=z['t']; labels=z['y']; ranks=z['ranks']; feeds=z['feed'];item=z['item'];sizes=z['size']
    val=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id','item_id','category_id','item_id__embedding_idx','history__item_id','history__item_id__embedding_idx','f1','f2','f3']).sort('feed_id')
    result={}; inputs={}; common=[]; oracle={}
    mnames=['category','near','real']
    row=0
    for r in val.iter_rows(named=True):
        ids=np.asarray(r['item_id']); o=np.argsort(ids); end=row+len(o);sl=slice(row,end)
        assert np.array_equal(ids[o],item[sl]) and np.all(feeds[sl]==r['feed_id'])
        q=lookup(raw,np.asarray(r['item_id__embedding_idx'])[o])
        ix=np.asarray(r['history__item_id__embedding_idx'],int); hitem=np.asarray(r['history__item_id'],int)
        _,unique=np.unique(hitem,return_index=True)
        horder=np.sort(unique[(hitem[unique]>0)&(ix[unique]>=0)])
        h=lookup(raw,ix[horder])
        sims=q@h.T
        cat=np.asarray(r['category_id'])[o]; f3=np.asarray(r['f3'],np.float32)[o].view('uint32')
        codes=assign(q,book)
        if len(h): common.append(np.column_stack((sims.max(1),sims[:,:min(16,len(h))].max(1),1/np.sqrt(1+horder[sims.argmax(1)]))))
        else: common.append(np.zeros((len(q),3),np.float32))
        wave='early' if FIT_END<dates[row]<=TUNE_END else ('late' if dates[row]>TUNE_END else 'fit')
        base=ranks[sl]/len(o); y=labels[sl]
        for field in BOUNDS:
            v=np.asarray(r[field],np.float32)[o]
            real,keep=groups(v,field)
            rng=np.random.default_rng(int(r['feed_id'])+29411)
            sg=[shuffle(real,v,keep,cat,rng,False),shuffle(real,v,keep,cat,rng,True),real]
            for name,g in zip(mnames,sg):
                k=field+'_'+name
                out,diag,sup=probe(g,(cat,f3,codes),horder,q,sims,base,keep)
                inputs.setdefault(k,[]).append(out)
                st=result.setdefault(wave,{}).setdefault(k,{})
                diag['rows']=len(o);diag['eligible']=int(keep.sum());diag['positive']=int(y.sum())
                diag['covered_positive']=int(y[sup].sum());diag['supported_feeds']=int(sup.any())
                diag['interior_same_group_assignment']=int((g[keep]==real[keep]).sum())
                for a,b in diag.items():st[a]=st.get(a,0)+b
            # Best possible recall if the incumbent's slots of every exact group are fixed.
            pred=ranks[sl].copy()
            for g in np.unique(real[y>0]):
                idx=np.flatnonzero(real==g)
                if len(idx)>1:
                    pos_order=idx[np.lexsort((pred[idx],y[idx]))]
                    pred[pos_order]=np.sort(pred[idx])
            oracle.setdefault(field,[]).append(pred)
        row=end
    assert row==len(item)
    np.savez(WORK/'features.npz',common=np.vstack(common).astype('float32'),
             **{k:np.vstack(z) for k,z in inputs.items()},**{'oracle_'+k:np.concatenate(l) for k,l in oracle.items()})
    (HERE/'structure.json').write_text(json.dumps(result,indent=2)+'\n')
    print({w:{k:{'pairs':v['pairs'],'nearest':round(v['same_nearest']/max(v['pairs'],1),4)} for k,v in a.items()} for w,a in result.items()},flush=True)

if __name__=='__main__': main()
