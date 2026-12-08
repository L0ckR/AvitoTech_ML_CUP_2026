import ctypes as ct
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,EXACT,SHARED,ORIGINAL,RECENT,VAL,lib
from ..exact_covisits.data import FILES,HIST
HC='history__category_id'
def mapping(values,keys):
    ix=np.searchsorted(keys,values).clip(0,len(keys)-1)
    return np.where(keys[ix]==values,ix,-1).astype('i4')
def catalogs():
    z=np.load(WORK/'graph.npz');ids=z['ids'];deg=np.diff(z['offsets']);vec=np.load(WORK/'vectors.npy',mmap_mode='r')
    # Category of a public candidate or a listing in an observed history is input data; no outcome is read here.
    q=pl.read_parquet(SHARED/'query.parquet',columns=['item_id','category_id']).rename({'category_id':'cat'})
    h=pl.read_parquet(ORIGINAL/'query-history.parquet',columns=['item_id','cat'])
    both=(pl.concat([q.cast(h.schema),h]).filter(pl.col('cat')>=0).group_by('item_id','cat').len()
          .sort('item_id','len','cat',descending=[False,True,False]).unique('item_id',keep='first',maintain_order=True))
    cat=np.full(len(ids),-1,'i4');ix=mapping(both['item_id'].to_numpy(),ids);ok=ix>=0;cat[ix[ok]]=both['cat'].to_numpy()[ok]
    valid=np.any(vec!=0,axis=1)
    _,group=np.unique(np.column_stack((cat,deg,valid)),axis=0,return_inverse=True)
    rng=np.random.default_rng(1469);order=np.lexsort((rng.random(len(ids)),group));g=group[order]
    ptr=np.r_[0,np.flatnonzero(np.diff(g))+1,len(g)];sham=np.arange(len(ids),dtype='i4')
    for a,b in zip(ptr[:-1],ptr[1:]):
        r=order[a:b];sham[r]=np.roll(r,1)
    assert np.array_equal(deg,deg[sham]) and np.array_equal(cat,cat[sham]) and np.array_equal(valid,valid[sham])
    np.savez(WORK/'map.npz',cat=cat,sham=sham)
    return z,cat,sham,valid
def hidden():
    z,cat,sham,valid=catalogs();ids=z['ids'];deg=np.diff(z['offsets'])
    old=pl.read_parquet(SHARED/'donors.parquet',columns=['user_id','timestamp'])
    recent=pl.read_parquet(RECENT/'roster.parquet')
    official=pl.read_parquet(str(VAL/'*.parquet'),columns=['user_id'])['user_id'].unique()
    chosen=(recent.filter(~pl.col('user_id').is_in(old['user_id'].implode())&~pl.col('user_id').is_in(official.implode()))
            .sort(pl.col('user_id').hash(seed=32117)).head(80000).sort('feed_id').with_row_index('q'))
    assert chosen['timestamp'].min()>old['timestamp'].max() and chosen['user_id'].n_unique()==len(chosen)
    h=(pl.scan_parquet(FILES).select('feed_id',HIST,HC).filter(pl.col('feed_id').is_in(chosen['feed_id'].implode())).collect()
       .join(chosen.select('feed_id','q'),on='feed_id',validate='1:1').select('q',HIST,HC).explode(HIST,HC).filter(pl.col(HIST)>0)
       .unique(['q',HIST],keep='first',maintain_order=True))
    h=h.with_columns(pl.Series('j',mapping(h[HIST].to_numpy(),ids)))
    j=h['j'].to_numpy();use=(j>=0)&(cat[j.clip(0)]==h[HC].to_numpy())&valid[j.clip(0)]
    # Keep a common exact-ID alphabet with the previous SVD baseline.
    old_ids=np.load(EXACT/'terms.npy',mmap_mode='r');use&=mapping(h[HIST].to_numpy(),old_ids)>=0
    take=(h.filter(pl.Series(use)).with_columns(pl.struct('q','j').hash(seed=8521).alias('random')).sort('q',HC,'random')
          .group_by('q',HC).agg(pl.col('j').head(2)).filter(pl.col('j').list.len()==2)
          .with_columns(pl.struct('q',HC).hash(seed=523211).alias('r')).sort('q','r').unique('q',keep='first',maintain_order=True))
    pos=take['j'].list.get(0).to_numpy();anchor=take['j'].list.get(1).to_numpy();q=take['q'].to_numpy();cats=take[HC].to_numpy()
    _,cell=np.unique(np.column_stack((cats,deg[pos])),axis=0,return_inverse=True)
    o=np.lexsort((np.random.default_rng(8244).random(len(q)),cell));cc=cell[o];st=np.r_[0,np.flatnonzero(np.diff(cc))+1,len(cc)]
    fg=(h['q'].to_numpy().astype('i8')<<32)+h[HIST].to_numpy();fg.sort()
    neg=np.full(len(pos),-1,'i4')
    for jump in (1,-1,2,-2,3,7,17,31,59):
        alt=o.copy()
        for l,r in zip(st[:-1],st[1:]):
            if r-l>1:alt[l:r]=np.roll(o[l:r],jump)
        cand=(q[o].astype('i8')<<32)+ids[pos[alt]]
        present=fg[np.searchsorted(fg,cand).clip(0,len(fg)-1)]==cand
        ok=(neg[o]<0)&(o!=alt)&~present
        neg[o[ok]]=pos[alt[ok]]
    keep=neg>=0;p,a,b,q=pos[keep],anchor[keep],neg[keep],q[keep]
    assert np.array_equal(cat[p],cat[b]) and np.array_equal(deg[p],deg[b]) and not np.any(p==a)
    dx=np.load(WORK/'docs.npy',mmap_mode='r');off=z['offsets']
    run=lib().shared;ptr=np.ctypeslib.ndpointer(dtype='i4',flags='C_CONTIGUOUS');run.argtypes=[ct.c_int,ptr,ptr,ptr,ptr,np.ctypeslib.ndpointer(dtype='u1',flags='C_CONTIGUOUS')]
    hit=[]
    for tap in (p,b):
        result=np.zeros(len(a),'u1');run(len(a),a.astype('i4'),tap.astype('i4'),off,dx,result);hit.append(result>0)
    np.savez(WORK/'hidden.npz',anchor=a,positive=p,negative=b,hit_positive=hit[0],hit_negative=hit[1],q=q)
    ret=dict(held_roster=len(chosen),rows_after_degree_and_category_match=len(q),joint_without_direct=int((~hit[0]&~hit[1]).sum()),training_uid_overlap=0,
             minimum_held_time=int(chosen['timestamp'].min()),maximum_train_time=int(old['timestamp'].max()),sham_changed_over_known=float(np.mean(sham[cat>=0]!=np.flatnonzero(cat>=0))),
             exact_degree_and_category_balance=True,matched_negative_absent_from_full_history=True)
    (HERE/'holdout.json').write_text(json.dumps(ret,indent=2)+'\n');print(ret,flush=True)
if __name__=='__main__':hidden()
