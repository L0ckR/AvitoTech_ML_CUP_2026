"""Verify that crossed responses and both alternatives occurred in both raw logged displays."""
import json
import numpy as np
import polars as pl
from scipy import sparse
from .data import HERE,WORK
from ..exact_covisits.data import FILES
from ..episode_return.train import Codebook,TRAIN

def main():
    unpack=np.load(WORK/'train.npz');feed=unpack['feed'];uid=unpack['uid'];time=unpack['ts'];p=np.load(WORK/'crossover.npz');pair=p['rows'];prop=p['properties'];held=p['held'];rng=np.random.default_rng(144193)
    pick=np.r_[rng.choice(np.flatnonzero(~held),80,replace=False),rng.choice(np.flatnonzero(held),80,replace=False)]
    sample=pair[pick];ids=feed[sample[:,:2].ravel()];C=['item_id','item_id__embedding_idx','category_id','target','pos']
    df=pl.scan_parquet(FILES).select('feed_id','user_id','timestamp',*C).filter(pl.col('feed_id').is_in(ids)).collect()
    docs={r['feed_id']:r for r in df.iter_rows(named=True)};book=Codebook(TRAIN);count=sparse.load_npz(WORK/'count.npz')
    matched=0;overlaps=0;exact_chosen_overlap=0;near=[];error=[]
    for j,(a,b,x,y) in zip(pick,sample):
        goods=[];positive=[];dist=[]
        for k,(row,win,lose) in enumerate([(a,x,y),(b,y,x)]):
            r=docs[int(feed[row])];cat=book.nodes(r[C[1]],r[C[2]]);label=np.array(r['target']);items=np.array(r['item_id']);slots=np.array(r['pos'])
            assert uid[row]==r['user_id'] and time[row]==r['timestamp']
            assert np.any((cat==win)&(label>0)) and np.any(cat==lose) and not np.any((cat==lose)&(label>0))
            assert np.all(cat[(cat>=0)&(label>0)]==win)
            have=np.bincount(cat[cat>=0],minlength=count.shape[1])
            np.testing.assert_array_equal(have,count[row].toarray().ravel())
            goods.append(set(items[cat>=0]));positive.append(set(items[(cat==win)&(label>0)]))
            dist.append(int(np.min(np.abs(slots[(cat==win)&(label>0)][:,None]-slots[cat==lose][None,:]))));matched+=1
        left=count[a].toarray()[0];right=count[b].toarray()[0];actual=np.sqrt(left/left.sum()*right/right.sum()).sum();error.append(abs(actual-prop[j,0]))
        overlaps+=bool(goods[0]&goods[1]);exact_chosen_overlap+=bool(positive[0]&goods[1]) or bool(positive[1]&goods[0]);near.extend(dist)
    assert max(error)<2e-6 and len(set(uid[sample[:,:2].ravel()]))==len(ids)
    report=dict(paired_demonstrations=int(len(pick)),raw_slates=matched,raw_shards_in_lookup=len(FILES),mismatched_response_or_menu_labels=0,pairs_with_any_exact_listing_overlap=overlaps,pairs_with_either_chosen_listing_also_offered_to_other_buyer=exact_chosen_overlap,median_minimum_slot_gap_to_competing_topic=float(np.median(near)),max_error_in_full_menu_similarity=float(max(error)))
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':main()
