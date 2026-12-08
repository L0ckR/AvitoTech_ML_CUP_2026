"""Zero future interactions at inference. Score through categorical residuals of historical audiences."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from .stage import WORK,HERE
from .factors import unit
from ..exact_covisits.data import VFILES,FILES,KEY,ID,HIST,WORK as EXACT,SHARED
from ..episode_return.train import Codebook,TRAIN,VAL

FNAME=['cross','within','all','cross_raw','swapped_buyer','swapped_item','cross_mass']
HIX='history__item_id__embedding_idx'
HCAT='history__category_id'

def hist_features(roster,files,book):
    inp=pl.scan_parquet(files).select(KEY,HIST,HIX,HCAT).filter(pl.col(KEY).is_in(roster[KEY].implode())).collect()
    h=(roster.join(inp,on=KEY,validate='1:1').select('q',HIST,HIX,HCAT,pl.int_ranges(0,pl.col(HIST).list.len()).alias('age'))
       .explode(HIST,HIX,HCAT,'age').filter(pl.col(HIST)>0).sort('q','age').unique(['q',HIST],keep='first',maintain_order=True))
    return h.select('q',pl.col(HIST).alias('item_id'),'age',pl.col(HCAT).alias('cat')).with_columns(pl.Series('node',book.nodes(h[HIX],h[HCAT])))

def output(query,history,ids,vec,degree,swaps,means,do_item_shuffle=True):
    n=len(query); nq=query['q'].max()+1; width=vec.shape[1]
    def terms(col):
        orig=col.to_numpy()
        ix=np.searchsorted(ids,orig).astype('i4')
        valid=(orig>0)&(ix<len(ids))&(ids[ix.clip(max=len(ids)-1)]==orig)
        ix[~valid]=-1
        return ix
    def projected(ix,node):
        d=np.where(ix>=0,degree[ix.clip(0)],0)
        take=np.asarray(vec[ix.clip(0)],dtype='f4')
        raw=unit(take)
        adj=unit(take-means[np.where(node>=0,node,len(means)-1)])
        reliability=np.sqrt(d/(d+5.)).astype('f4')
        return adj*reliability[:,None],raw*reliability[:,None],d
    ci=terms(query[ID]);hi=terms(history[ID])
    qs=query['q'].to_numpy();hc=history['cat'].to_numpy().astype('i4')
    cs=query['category_id'].to_numpy().astype('i4')
    nd=query['node'].to_numpy()
    # For the null, the item's audience is reassigned within wave, topic, and log-count;
    # no target, rank or buyer-history feature participates in this permutation.
    perm=ci.copy()
    d=np.where(ci>=0,degree[ci.clip(0)],0)
    if do_item_shuffle:
        rng=np.random.default_rng(176305)
        for wave in query['wave'].unique():
            keys=np.flatnonzero((query['wave']==wave).to_numpy()&(d>0))
            # Deduplicate listings within topic: repeated listing occurrences receive the same substitute ID.
            ledger=(pl.DataFrame({'id':ci[keys],'node':nd[keys],'bucket':np.floor(np.log2(d[keys])).astype('i4')})
                    .unique(['node','id']).sort('node','bucket','id'))
            lid,ln,lb=[ledger[k].to_numpy() for k in ['id','node','bucket']]
            clone=lid.copy();bound=np.r_[0,np.flatnonzero((ln[1:]!=ln[:-1])|(lb[1:]!=lb[:-1]))+1,len(lid)]
            for a,b in zip(bound,bound[1:]):
                window=rng.permutation(b-a)+a
                clone[window]=lid[np.roll(window,1)]
            refs=ledger.select('node','id').with_columns(pl.Series('alternate',clone))
            ix=(pl.DataFrame({'node':nd[keys],'id':ci[keys]}).join(refs,on=['node','id'],validate='m:1',maintain_order='left'))
            perm[keys]=ix['alternate'].to_numpy()
    counts=np.bincount(qs,minlength=nq)
    hq=history['q'].to_numpy()
    hc=np.where((hc>=0)&(hc<54),hc,54);cs=np.where((cs>=0)&(cs<54),cs,54)
    cols=55
    sums=np.zeros((nq,cols,width),'f4');raws=np.zeros_like(sums);mass=np.zeros((nq,cols),'f4')
    hw=2.**(-history['age'].to_numpy()/48)
    for a in range(0,len(history),50000):
        b=min(a+50000,len(history));sel=slice(a,b)
        adj,raw,d=projected(hi[sel],history['node'].to_numpy()[sel])
        w=(hw[sel]*(d>0)).astype('f4')
        np.add.at(sums,(hq[sel],hc[sel]),adj*w[:,None])
        np.add.at(raws,(hq[sel],hc[sel]),raw*w[:,None])
        np.add.at(mass,(hq[sel],hc[sel]),w)
    allsum=sums.sum(axis=1);allraw=raws.sum(axis=1);allmass=mass.sum(axis=1)
    out=np.zeros((n,len(FNAME)),'f4')
    for a in range(0,n,40000):
        sl=slice(a,a+40000);q=qs[sl];c=cs[sl];other=swaps[q]
        adj,raw,d=projected(ci[sl],nd[sl]);placebo,_,_=projected(perm[sl],nd[sl])
        comb=allsum[q]-sums[q,c];weight=allmass[q]-mass[q,c]
        def dot(lhs,rhs,available):
            return np.einsum('ij,ij->i',lhs,unit(rhs))*(available>1e-4)
        out[sl]=np.column_stack((dot(adj,comb,weight),dot(adj,sums[q,c],mass[q,c]),dot(adj,allsum[q],allmass[q]),
                      dot(raw,allraw[q]-raws[q,c],weight),dot(adj,allsum[other]-sums[other,c],allmass[other]-mass[other,c]),
                      dot(placebo,comb,weight),np.where(d>0,weight,0)))
    assert np.isfinite(out).all()
    return out

def main():
    queries=pl.read_parquet(SHARED/'query.parquet')
    roster=pl.read_parquet(EXACT/'queries.parquet')
    h=pl.concat([hist_features(roster.filter(pl.col('wave')==k),files,Codebook(directory)) for k,files,directory in
                         [('h',FILES,TRAIN),('v',VFILES,VAL)]]).sort('q','age')
    ids=np.load(EXACT/'terms.npy');chk=np.fromfile(EXACT/'history.bin',dtype='i4').reshape(-1,3)
    assert np.array_equal(h['q'],chk[:,0]) and np.array_equal(h['age'],chk[:,2]) and np.array_equal(h[ID],ids[chk[:,1]])
    h.write_parquet(WORK/'query-history.parquet')
    score=output(queries,h,ids,np.load(WORK/'item-factors.npy',mmap_mode='r'),np.load(WORK/'degree.npy'),
                 np.fromfile(EXACT/'matched.bin',dtype='i4'),np.load(WORK/'means.npy'))
    np.save(WORK/'scores.npy',score)
    print('scores',score.shape,np.mean(score[:,6]>0))
if __name__=='__main__':main()
