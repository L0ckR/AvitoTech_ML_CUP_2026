"""Independent exact chronology and group-score audit from original lists."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,PROS,H,FILES,TRAIN,VAL,Codebook,roster
from ..episode_return.train import BOOK,embeddings
from ..organic_choices.data import CUT

def main():
    source=pl.read_parquet(WORK/'source.parquet')
    lab=pl.read_parquet(WORK/'labels.parquet')
    rng=np.random.default_rng(76480)
    ids=rng.choice(source['feed_id'].unique().sort().to_numpy(),350,replace=False)
    offers=pl.read_parquet(PROS/'earlier.parquet').filter(pl.col('feed_id').is_in(pl.Series(ids).implode()))
    nxt,_=roster(FILES)
    pairs=nxt.filter(pl.col('feed_id').is_in(pl.Series(ids).implode()))
    after=pl.read_parquet(PROS/'later.parquet').filter(pl.col('feed_id').is_in(pairs['next_feed_id'].implode()))
    parsed=lab.filter(pl.col('feed_id').is_in(pl.Series(ids).implode()))
    dst={r['feed_id']:r for r in after.iter_rows(named=True)}
    future=dict(pairs.select('feed_id','next_feed_id').iter_rows())
    lookup={r['feed_id']:r for r in parsed.iter_rows(named=True)}
    groups={(r['feed_id'],r['node']):r for r in source.filter(pl.col('feed_id').is_in(pl.Series(ids).implode())).iter_rows(named=True)}
    centers=np.load(BOOK)['first'].astype(float);vec=embeddings(TRAIN)
    def nodes(ix,cat):
        ix=np.array(ix);cat=np.asarray(cat,dtype=np.int32)
        ok=(ix>=0)&(cat>=0)&(cat<54)
        v=vec[ix[ok]].astype(float)
        den=np.linalg.norm(v,axis=1)
        sid=np.argmin(np.sum(centers**2,axis=1)-2*(v/np.maximum(den[:,None],1e-12))@centers.T,axis=1)
        out=np.full(len(ix),-1);out[ok]=np.where(den>0,64*cat[ok]+sid,-1);return out
    touched=0
    for r in offers.iter_rows(named=True):
        f=r['feed_id'];b=dst[future[f]]
        hist=[tuple(row) for row in zip(r[H[0]],r[H[3]],r[H[4]])]
        recent=list(zip(b[H[0]],b[H[3]],b[H[4]]))
        where=[j for j in range(len(recent)-7) if recent[j:j+8]==hist[:8]]
        assert len(where)==1 and len(set(x[0] for x in hist[:8] if x[0]>0))>=3
        seen=set(r[H[0]])|set(r['item_id'])
        for j in range(where[0]-1,-1,-1):
            it,typ,src=recent[j]
            if it<=0 or it in seen:continue
            seen.add(it)
            if typ==1 and src==1:break
        else:raise AssertionError("missing eligible outside action")
        got=lookup[f];assert got['future_id']==it
        g=nodes([b[H[1]][j]],[b[H[2]][j]])[0]
        assert g==got['future_node']
        cand=nodes(r['item_id__embedding_idx'],r['category_id']);hn=nodes(r[H[1]][:96],r[H[2]][:96])
        assert g in cand
        for k in np.unique(cand[cand>=0]):
            rec=groups[f,k];mask=cand==k
            assert rec['future']==(k==g) and rec['current']==max(np.asarray(r['target'])[mask])
            assert rec['offered']==int(mask.sum()) and abs(rec['share']-mask.sum()/(cand>=0).sum())<1e-8
            assert rec['history_count']==int(((hn==k)&(np.asarray(r[H[0]][:96])>0)).sum())
            touched+=1
    assert touched==len(groups)
    # Every group's sum of rotated quality columns within a category must conserve the original total.
    delta=source.select('feed_id','category',*[(pl.col('offered')*(pl.col(k+'_mean')-pl.col(k+'_mean_s'))).alias(k) for k in ['cos','f1','f2','f3','f4','f5']]).group_by('feed_id','category').sum()
    maxdiff=float(np.max(np.abs(delta.select('cos','f1','f2','f3','f4','f5').to_numpy())))
    assert maxdiff<1e-3
    result=dict(raw_buyers=len(ids),source_groups=touched,overlap_with_current_or_prior_ids=0,maximum_category_rotation_sum_roundoff=maxdiff)
    (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

if __name__=='__main__':main()
