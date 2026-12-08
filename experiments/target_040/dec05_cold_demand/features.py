"""Predict source demand of previously unseen listings from content and local residual neighborhoods."""
import json
from pathlib import Path
import numpy as np
import numba as nb
import polars as pl
from scipy.stats import spearmanr
from ..dec04_catalog.catalog import OUT as CAT,age
from ..dec04_signal.competition import FLAT,load,normalized
from ..dec04_signal.semantic import bank

OUT=CAT.parent/'dec05_cold_demand'
SEED=512233
TYPES=('supply','history_users','event2_users','event3plus_users')
WIDTH=4
TABLES=6
BITS=9
PROJ=48

def gather(off,n):
    return np.arange(n.sum())+np.repeat(off-n.cumsum()+n,n)

@nb.njit
def counts(ix,n,off,items,types,lookup,demand,warm):
    last=np.full(demand.shape,-1,np.int32)
    for f in ix:
        for j in range(off[f],off[f]+n[f]):
            item=items[j]
            if item<=0 or item>=len(lookup):continue
            warm[item]=True
            s=lookup[item]
            if s<0:continue
            if last[s,0]!=f:
                demand[s,0]+=1
                last[s,0]=f
            k=1 if types[j]==2 else (2 if types[j]>=3 else 0)
            if k>0 and last[s,k]!=f:
                demand[s,k]+=1
                last[s,k]=f


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    ids=np.load(CAT/'source-feed-indices.npy')
    t=pl.read_parquet(FLAT/'train/feeds.parquet')
    val,test=[pl.read_parquet(FLAT/s/'feeds.parquet') for s in ('val','test')]
    users=t['user_id'].to_numpy()[ids]
    forbidden=np.r_[val['user_id'].to_numpy(),test['user_id'].to_numpy()]
    source_time=int(t['timestamp'].to_numpy()[ids].max())
    if np.isin(users,forbidden[forbidden>0]).any() or source_time>=min(val['timestamp'].min(),test['timestamp'].min()):
        raise ValueError('Non-chronological or overlapping source buyers')
    if len(np.unique(users[users>0]))!=(users>0).sum():raise ValueError('Repeated source buyer')
    n=t['M'].to_numpy()[ids];off=t['cand_off'].to_numpy()[ids]
    rng=np.random.default_rng(SEED)
    rows=np.r_[off+rng.integers(n),off+rng.integers(n)]
    raw=load('train','cand_item_id')[rows]
    ei=load('train','cand_emb_idx')[rows]
    valid=(raw>0)&(ei>=0)
    _,first=np.unique(raw[valid],return_index=True)
    rr=np.flatnonzero(valid)[first]
    check=np.unique(np.r_[load('val','cand_item_id'),load('test','cand_item_id')])
    rr=rr[~np.isin(raw[rr],check)]
    key=np.load(CAT/'item-ids.npy',mmap_mode='r')
    loc=np.searchsorted(key,raw[rr])
    np.testing.assert_array_equal(key[loc],raw[rr])
    supply=np.load(CAT/'item-count.npy',mmap_mode='r')[loc]
    # Two random impressions per slate oversample frequent listings. Downweight their inclusion probability.
    prior=1/np.maximum(np.sqrt(supply),1.)
    keep=np.sort(rng.choice(len(rr),min(450000,len(rr)),replace=False,p=prior/prior.sum()))
    rr=rr[keep];loc=loc[keep];supply=supply[keep]
    maximum=json.loads((OUT.parent/'dec04_bounded_features/priors-source.json').read_text())['max_item_id']
    look=np.full(maximum+1,-1,'i4');look[raw[rr]]=np.arange(len(rr),dtype='i4')
    demand=np.zeros((len(rr),3),'i4');warm=np.zeros(maximum+1,bool)
    counts(ids,t['H'].to_numpy(),t['hist_off'].to_numpy(),load('train','hist_item_id'),load('train','hist_event_type'),look,demand,warm)
    out=np.column_stack([supply,demand])
    cat=load('train','cand_category_id')[rows[rr]].astype('i4')
    region=np.load(CAT/'region-id.npy',mmap_mode='r')[loc]
    a=np.maximum(-np.load(CAT/'properties.npy',mmap_mode='r')[loc,0],0.)
    emb=np.array(bank('train')[ei[rr]])
    np.savez(OUT/'donors.npz',item=raw[rr],emb=emb,age=a,category=cat,region=region,y=out)
    for s in ('val','test'):
        it=load(s,'cand_item_id'); valid=(it>0)&(it<=maximum)
        any_hist=np.zeros(len(it),bool);any_hist[valid]=warm[it[valid]];np.save(OUT/f'{s}-source-history.npy',any_hist)
    rep={'feeds':len(ids),'catalog_items':len(key),'source_max_time':source_time,'source_item_samples':len(rr),'excluded_val_test_item_overlap':int(np.isin(raw[rr],check).sum()),
         'history_users':int((demand[:,0]>0).sum()),'any_history_by_type':(out>0).sum(0).tolist(),'source_click_labels':0}
    (OUT/'source.json').write_text(json.dumps(rep,indent=2)+'\n');print('donors',rep,flush=True)

if __name__=='__main__':prepare()
