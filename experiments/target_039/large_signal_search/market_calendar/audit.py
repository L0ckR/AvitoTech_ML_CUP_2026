"""Rebuild allowed source triplets by explicit loops over a fixed random sample of raw feeds."""
import json
import numpy as np
import polars as pl
from .codebook import WORK,HERE
from .stage import COL,FILES,topics

def main():
    src=np.load(WORK/'source.npz');rawfeeds=src['feed_id'];tri=src['tri']
    rng=np.random.default_rng(6513)
    sample=np.r_[rng.choice(np.flatnonzero(tri.min(1)>=0),256,replace=False),
                 rng.choice(np.flatnonzero(tri.min(1)<0),64,replace=False)]
    expected={int(rawfeeds[k]):tri[k] for k in sample}
    frame=(pl.scan_parquet(FILES).select('feed_id',*COL).filter(pl.col('feed_id').is_in(pl.Series(list(expected)).implode())).collect())
    assert len(frame)==len(expected)
    code=np.load(WORK/'train-sid.npy',mmap_mode='r')
    for row in frame.iter_rows(named=True):
        idx,ix,cat,pos,y=[np.asarray(row[k]) for k in COL]
        nodes=topics(ix,cat,code);order=np.lexsort((idx,pos));last=max(pos)
        neg=[k for k in order if y[k]==0 and idx[k]>0 and ix[k]>=0 and 2<=pos[k]<=last-2]
        possible=set()
        for a in order:
            if y[a]!=1 or idx[a]<=0 or ix[a]<0 or not 2<=pos[a]<=last-2:continue
            lo=[k for k in neg if pos[k]<pos[a]]
            hi=[k for k in neg if pos[k]>pos[a]]
            if not lo or not hi:continue
            b,c=lo[-1],hi[0]
            if max(pos[a]-pos[b],pos[c]-pos[a])<=12 and len(set(idx[[a,b,c]]))==3:
                possible.add(tuple(nodes[[a,b,c]]))
        truth=expected[row['feed_id']]
        if truth.min()>=0:assert tuple(truth) in possible
        else:assert not all(k.min()>=0 for k in map(np.asarray,possible)) or not possible
    report={'compared_source_feeds':len(frame),'with_observed_triplet':256,'without_observed_triplet':64,
            'raw_arrays_checked':['item_id','target','pos','category_id','item_id__embedding_idx'],
            'triplets_consistent_with_original_positives_and_both_neighbors':True}
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)

if __name__=='__main__':main()
