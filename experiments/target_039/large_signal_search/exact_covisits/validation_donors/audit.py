"""Reconstruct allowed documents without using the native score and replay raw item intersections."""
import numpy as np
import polars as pl
from .stage import WORK,HERE,VAL,load_shard,save
from ...sequential_transducer.stage import inventory

def main():
    bank=dict(np.load(WORK/'bank.npz'));rng=np.random.default_rng(710623)
    actual_val=pl.scan_parquet(str(VAL/'*.parquet'))
    check_idx=rng.choice(len(bank['u']),24,replace=False)
    for arm in ('val','train'):
        keys=bank['donor_feed' if arm=='val' else 'train_f'][check_idx];needs=set(keys.tolist());found={}
        if arm=='val':
            scraped=actual_val.select('feed_id','user_id','timestamp','history__item_id').filter(pl.col('feed_id').is_in(keys)).collect()
            frames=[scraped]
        else:
            allpaths=inventory('train');frames=[]
            for p in range(512):
                f=load_shard(p,('feed',))[0];ix=np.flatnonzero(np.isin(f,keys))
                if not len(ix):continue
                frames.append(pl.scan_parquet(allpaths[p]).select('feed_id','user_id','timestamp','history__item_id').filter(pl.col('feed_id').is_in(keys)).collect())
        for frame in frames:
            for feed,u,t,hist in frame.iter_rows():found[feed]=(u,t,np.unique(np.array([i for i in hist if i>0],dtype='i4')))
        assert set(found)==needs
        for j,key in zip(check_idx,keys):
            p=bank[arm+'_ptr'];orig=bank[arm][p[j]:p[j+1]]
            uid,t,h=found[int(key)];np.testing.assert_array_equal(h,orig)
            assert uid==bank['u' if arm=='val' else 'train_u'][j] and t==bank['ts' if arm=='val' else 'train_t'][j]
    checked=0;positive=0;all_owner_checks=0
    for k in ('val','test'):
        q=dict(np.load(WORK/(k+'-query.npz')));groups=np.repeat(np.arange(len(q['u'])),np.diff(q['ip']))
        for arm in ('val','train','sham'):
            data=bank[arm];ptr=bank[arm+'_ptr'];docs=np.repeat(np.arange(len(ptr)-1,dtype='i4'),np.diff(ptr))
            sc=np.load(WORK/(k+'-'+arm+'.npy'))
            ix=np.r_[rng.choice(len(sc),180,replace=False),rng.choice(np.flatnonzero(sc[:,1]>=0),30,replace=False)]
            wanted=np.unique(q['items'][ix]);selected=np.isin(data,wanted)
            histories={int(a):np.unique(docs[selected][data[selected]==a]) for a in wanted}
            for col in (0,1):
                valid=sc[:,col]>=0
                qq=groups[valid];dd=sc[valid,col]
                assert np.all(bank['ts'][dd]<q['t'][qq]) and np.all(bank['u'][dd]!=q['u'][qq])
                if arm=='train':assert np.all(bank['train_t'][dd]<q['t'][qq]) and np.all(bank['train_u'][dd]!=q['u'][qq])
                if col==1 or k=='test':assert np.all(q['t'][qq]<=bank['valid_through'][dd])
                else:assert np.all(bank['block'][dd]==q['block'][qq]-1) and np.all(bank['fixed'][dd])
                all_owner_checks+=len(dd)
                for row in ix:
                    j=groups[row];cc=int(q['items'][row]);user=q['u'][j];ts=q['t'][j];block=q['block'][j]
                    active=(bank['ts']<ts)&(bank['u']!=user)
                    if arm=='train':active&=bank['train_u']!=user
                    if col==0 and k!='test':active&=(block>0)&(bank['block']==block-1)
                    elig=np.flatnonzero(active)
                    # Reconstruct each buyer's single latest snapshot directly by timestamp.
                    # For the fixed bank duplicates of any one buyer also collapse in the previous block.
                    order=elig[np.lexsort((bank['donor_feed'][elig],-bank['ts'][elig],bank['u'][elig]))]
                    if len(order):order=order[np.r_[True,bank['u'][order[1:]]!=bank['u'][order[:-1]]]]
                    candidate_docs=np.intersect1d(histories[cc],order)
                    hist=set(q['hist'][q['hp'][j]:q['hp'][j+1]].tolist());hist.discard(cc)
                    expect=any(bool(hist.intersection(data[ptr[di]:ptr[di+1]].tolist())) for di in candidate_docs)
                    assert expect==(sc[row,col]>=0)
                    checked+=1;positive+=int(expect)
    save('audit',dict(raw_val_profiles=len(check_idx),raw_train_profiles=len(check_idx),all_exported_time_owner_checks=all_owner_checks,
        candidate_binary_checks=checked,positive_recomputed=positive,errors=0))
if __name__=='__main__':main()
