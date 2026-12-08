"""Select a balanced offer sample and demonstrated choices with local position-matched rivals."""
import json
import numpy as np
import polars as pl
from .codebook import WORK,HERE
from ..exact_covisits.data import FILES
from ..exact_covisits.release.features import VAL,TEST

COL=['item_id','item_id__embedding_idx','category_id','pos','target']
SPECIAL=np.array([13,2,3,50,6,10])
def cohort(h):
    out=np.full(len(h),6,'i1')
    for i,k in enumerate(SPECIAL):out[h==k]=i
    out[h<0]=7
    return out

def topics(ix,c,book):
    ix=np.asarray(ix);c=np.asarray(c).astype('i4')
    sid=book[np.maximum(ix,0)].astype('i4')
    return np.where((ix>=0)&(sid>=0)&(c>=0)&(c<54),64*c+sid,-1).astype('i2')

def take(path, roster, code,seed):
    raw=(pl.scan_parquet(path).filter(pl.col('feed_id').is_in(roster.implode()))
         .select('feed_id','timestamp','user_id',pl.col('history__category_id').list.first().fill_null(-1).alias('hc'),*COL)
         .collect().sort('feed_id'))
    n=raw['item_id'].list.len().to_numpy().astype(int)
    starts=np.r_[0,n.cumsum()[:-1]]
    rows=np.repeat(np.arange(len(n),dtype='i4'),n)
    item,ix,cat,pos,y=(raw[c].explode().to_numpy() for c in COL)
    rng=np.random.default_rng(seed);h=cohort(raw['hc'].to_numpy())
    # Equal total offer weight per buyer. Systematic sampling has equal inclusion probability across list positions.
    grid=(np.arange(8)[None,:]+rng.random((len(n),1)))/8
    select=starts[:,None]+(grid*n[:,None]).astype(int)
    supply=topics(ix[select],cat[select],code)
    # Original slot exists only on production. All ranking inputs on the official slates are permutation invariant.
    order=np.lexsort((item,pos,rows));crows=rows[order];yy=y[order];pp=pos[order].astype('i4');ii=item[order];c=cat[order]
    last=np.maximum.reduceat(pp,starts)
    inner=(pp>=2)&(pp<=last[crows]-2)&(ii>0)&(ix[order]>=0)
    seq=np.arange(len(ii))
    neg=inner&(yy==0)
    left=np.maximum.accumulate(np.where(neg,seq,-1))
    right=np.minimum.accumulate(np.where(neg,seq,len(ii))[::-1])[::-1]
    left=left.clip(0,len(ii)-1);right=right.clip(0,len(ii)-1)
    valid=(inner&(yy==1)&neg[left]&neg[right]&(crows==crows[left])&(crows==crows[right])&
           (ii!=ii[left])&(ii!=ii[right])&(ii[left]!=ii[right])&
           ((pp-pp[left])>=1)&((pp[right]-pp)>=1)&((pp-pp[left])<=12)&((pp[right]-pp)<=12))
    choices=np.flatnonzero(valid)
    shuffled=rng.permutation(choices)
    rid,first=np.unique(crows[shuffled],return_index=True)
    a=shuffled[first]
    tri=np.full((len(n),3),-1,'i2');j=order[np.column_stack((a,left[a],right[a]))]
    tri[rid]=topics(ix[j],cat[j],code)
    meta={k:raw[k].to_numpy() for k in ['feed_id','timestamp','user_id']}
    return {**meta,'h':h,'supply':supply,'tri':tri,'size':n.astype('i2')}

def main():
    valtest=[pl.scan_parquet(str(root/'*.parquet')).select('user_id').filter(pl.col('user_id')>0).unique().collect() for root in [VAL,TEST]]
    excluded=pl.concat(valtest)['user_id'].unique()
    first=(pl.scan_parquet(FILES).select('feed_id','timestamp','user_id').filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(excluded.implode()))
           .sort('user_id','timestamp','feed_id').unique('user_id',keep='first',maintain_order=True).collect())
    assert first['user_id'].n_unique()==len(first)
    roster=first['feed_id'];code=np.load(WORK/'train-sid.npy',mmap_mode='r');parts=[]
    for j,path in enumerate(FILES):
        parts.append(take(path,roster,code,73148+j))
        if (j+1)%64==0:print('shards',j+1,flush=True)
    d={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
    assert len(d['feed_id'])==len(first) and not np.intersect1d(d['user_id'],excluded.to_numpy()).size
    assert d['timestamp'].max()<pl.scan_parquet(str(VAL/'*.parquet')).select(pl.col('timestamp').min()).collect().item()
    np.savez(WORK/'source.npz',**d)
    report={'shards':len(FILES),'buyers':len(first),'observed_offer_slots':int((d['supply']>=0).sum()),
            'source_candidate_rows':int(d['size'].sum()),'distinct_real_eligible_triplets':int(np.all(d['tri']>=0,axis=1).sum()),
            'first_ts':int(d['timestamp'].min()),'last_ts':int(d['timestamp'].max()),'excluded_official_users':len(excluded)}
    (HERE/'source.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)

if __name__=='__main__':
    main()
