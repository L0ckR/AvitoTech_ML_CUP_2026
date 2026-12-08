"""Replace the sampled hard negative by every eligible candidate in unseen held slates."""
import json
import numpy as np
import polars as pl
from .prepare import WORK,HERE,LOW,HIGH
from ...market.graph import ROSTER,RAW_TRAIN,embeddings
from ...recovered_query.model import lookup


def key(x):return np.ascontiguousarray(x[:12]).tobytes()


def main():
    with np.load(WORK/'data.npz') as pack:vec=pack['vec'];tr=pack['train'];te=pack['test'];feed=pack['test_feed']
    seen={key(v) for v in vec[np.unique(tr)]}
    uq,first=np.unique(feed,return_index=True); rr=np.random.default_rng(18107)
    ku=rr.permutation(len(uq))[:5500];target=uq[ku]
    selected={int(i):j for i,j in zip(target,first[ku])}
    raw=pl.scan_parquet(list(json.loads(ROSTER.read_text()).values())).filter(pl.col('feed_id').is_in(pl.Series(target))).select(
        'feed_id','item_id','item_id__embedding_idx','category_id','f1','f2','f3').collect()
    mem=embeddings(RAW_TRAIN)
    pairs=[];labels=[];sizes=[];fid=[];cross=[]
    for row in raw.iter_rows(named=True):
        j=selected[row['feed_id']]
        q=lookup(mem,np.asarray(row['item_id__embedding_idx'],int)); fingerprints=[key(v) for v in q]
        def one(i):
            matches=[z for z,k in enumerate(fingerprints) if k==key(vec[i])]
            return matches[0] if len(matches)==1 else None
        a,b=one(te[j,0]),one(te[j,1])
        if a is None or b is None:continue
        f1,f2,f3,cat=(np.asarray(row[x]) for x in ['f1','f2','f3','category_id'])
        if not (f1[a]==f1[b] and cat[a]==cat[b] and f3[a]==f3[b]):continue
        candidates=[k for k,x in enumerate(fingerprints) if k!=a and np.any(q[k]) and x not in seen and LOW<f1[k]<HIGH
                    and cat[k]==cat[b] and f3[k]==f3[b] and f2[k]==f2[b] and row['item_id'][k]!=row['item_id'][a]]
        if not candidates:continue
        truth=f1[candidates]==f1[a]
        if not truth.any() or truth.all():continue
        pairs.append(np.column_stack((np.broadcast_to(q[a],(len(truth),128)),q[candidates])))
        labels.extend(truth);sizes.append(len(truth));fid.append(row['feed_id']);cross.append(f2[a]!=f2[b])
    np.savez(WORK/'slate_pairs.npz',pairs=np.vstack(pairs),y=np.array(labels),sizes=np.array(sizes),feeds=np.array(fid),cross=np.array(cross))
    print({'slates':len(sizes),'pairs':len(labels),'positive':int(np.sum(labels)),'median':np.median(sizes)},flush=True)


if __name__=='__main__':main()
