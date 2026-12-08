import json
from pathlib import Path
import numpy as np
import polars as pl
from ..data import WORK as SOURCE,SUP,WIDTH,ROSTER,VAL,TEST
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-prefix-item-memory')

def main():
    WORK.mkdir(exist_ok=True)
    raw=np.load(SUP/'val/item.npy');query_ids=np.unique(raw[raw>0]);fit=np.load(SOURCE/'organic-fit.npy')
    hist=np.load(SOURCE/'organic-history.npy',mmap_mode='r');items=np.load(SOURCE/'train-items.npy',mmap_mode='r')
    code=np.load(SOURCE/'train-codes.npy',mmap_mode='r');category=np.load(SOURCE/'organic-cat.npy',mmap_mode='r')
    f=np.load(SOURCE/'organic-feed.npy')
    roster=pl.read_parquet(ROSTER/'roster.parquet',columns=['feed_id','user_id','timestamp'])
    r=pl.DataFrame(dict(feed_id=f)).join(roster,on='feed_id',how='left',validate='1:1',maintain_order='left')
    assert r['user_id'].null_count()==0 and r['user_id'].min()>0 and r['user_id'].n_unique()==len(f)
    for p in [VAL,TEST]:
        future=pl.scan_parquet(str(p/'*.parquet')).select('user_id','timestamp').collect()
        assert not np.intersect1d(r['user_id'],future['user_id']).size and r['timestamp'].max()<future['timestamp'].min()
    allow=np.isin(items,query_ids)
    sel=[]
    for low in range(0,len(hist),8192):
        s=hist[low:low+8192];avail=(s>0).sum(1);row,col=np.nonzero(allow[s]&(np.arange(WIDTH)[None,:]+4<avail[:,None]))
        t=s[row,col];past=items[s[row]];off=np.arange(WIDTH)[None,:]
        # All older archived slots are checked, removing duplicate ID/buyer observations (including repeat actions with another code).
        ok=(items[t]>0)&(code[t]>0)&(category[low+row,col]>0)&~np.any((past==items[t,None])&(off>col[:,None]),axis=1)
        sel.append(np.column_stack([low+row[ok],col[ok],t[ok],items[t[ok]],code[t[ok]],category[low+row[ok],col[ok]]]).astype('i4'))
    data=np.concatenate(sel);who,slot,t,ids,sid,ca=data.T
    assert len(data)==pl.DataFrame({'w':who,'i':ids}).unique().height
    # Keep only reproducible catalog descriptors when the same ID's training vector snapshots differ across donors.
    q=pl.DataFrame(dict(id=ids,sid=sid,cat=ca)).group_by('id').agg(pl.col('sid').n_unique().alias('sn'),pl.col('cat').n_unique().alias('cn'))
    rejected=q.filter((pl.col('sn')!=1)|(pl.col('cn')!=1))['id'].to_numpy()
    data=data[~np.isin(ids,rejected)]
    data=data[np.lexsort((data[:,0],data[:,3]))];items=data[:,3];uni,idx,ct=np.unique(items,return_inverse=True,return_counts=True)
    # For each degree neighborhood within exact SID/category, cyclically permute contiguous ID blocks.
    # An offset >= largest block and <= n-largest block guarantees that no state returns to its own item.
    g=idx;rep_l=np.r_[0,np.cumsum(ct)[:-1]]
    a=data[rep_l];degree=np.floor(np.log2(ct)).astype('i4')
    base=(a[:,5].astype('i8')*4097+a[:,4])*32+degree
    rr=np.random.default_rng(492611);o=np.lexsort((rr.random(len(base)),base));sb=base[o]
    st=np.r_[0,np.flatnonzero(np.diff(sb))+1];lens=np.diff(np.r_[st,len(sb)])
    perm=np.full(len(data),-1,'i4');ratio=[]
    for h,n in zip(st,lens):
        part=o[h:h+n]
        if len(part)<2:continue
        largest=int(ct[part].max());total=int(ct[part].sum())
        if largest>total-largest:continue
        rows=np.concatenate([np.arange(rep_l[j],rep_l[j]+ct[j],dtype='i4') for j in part])
        shift=int(rr.integers(largest,total-largest+1))
        perm[rows]=np.roll(rows,shift)
    keep=perm>=0
    assert np.all(data[perm[keep],3]!=data[keep,3]) and np.all(data[perm[keep],4:]==data[keep,4:])
    np.testing.assert_array_equal(np.sort(perm[keep]),np.flatnonzero(keep))
    loc=np.flatnonzero(keep)
    old2new=np.full(len(keep),-1,'i4');old2new[loc]=np.arange(len(loc))
    rhs=old2new[perm[loc]]; data=data[loc]
    assert (rhs>=0).all() and np.all(np.floor(np.log2(ct[idx[loc]]))==np.floor(np.log2(ct[idx[perm[loc]]])))
    np.save(WORK/'events.npy',data);np.save(WORK/'perm.npy',rhs)
    coverage={'organic_buyers':len(f),'raw_count_selected':sum(len(z) for z in sel),'IDs_with_inconsistent_book_or_category':len(rejected),
        'after_stable_id':len(keep),'after_exact_sham':len(loc),'exact_ids_in_bank':len(np.unique(data[:,3])),
        'independent_donor_buyers':len(np.unique(data[:,0])),'seen_by_encoder_training':int(fit[data[:,0]].sum()),
        'independent_encoder_holdout':int((~fit[data[:,0]]).sum()),'scorable_official_rows':int(np.isin(raw,data[:,3]).sum()),
        'source_time_max':int(r['timestamp'].max()),'val_time_min':int(np.load(SUP/'val/timestamp.npy').min())}
    print(coverage,flush=True);(HERE/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
if __name__=='__main__':main()
