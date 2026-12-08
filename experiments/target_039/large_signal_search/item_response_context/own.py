"""Census of exact (buyer, listing) repeats from all training impressions into official validation."""
import numpy as np
from .bank import ROOT,WORK,save
from ..slate_state_distribution.run import PACK,ARCH
from ..target_guided_updates.evaluate import assess


def pack(u,i):return u.astype('u8')<<np.uint64(32)|i.astype('u4').astype('u8')


def main():
    with np.load(PACK/'val.npz') as q:
        lengths=np.diff(q['offset']);uid=np.repeat(q['uid'],lengths);item=q['item'];ff=np.repeat(q['feed'],lengths);x=q['raw']
        order=np.lexsort((item,ff));u=uid[order];item=item[order];x=x[order];f=ff[order];t=np.repeat(q['ts'],lengths)[order]
    with np.load(ARCH) as q:
        base=q['b'];y=q['y'];off=q['off'];masks={k:q[k] for k in ['fit','cal','early','late']}
        np.testing.assert_array_equal(q['f'],f);np.testing.assert_array_equal(q['i'],item)
    positive_uid=np.unique(u[u>0]);pairs=pack(u.clip(0),item);unique=np.unique(pairs[u>0]);lookup=np.searchsorted(unique,pairs).clip(0,len(unique)-1)
    counts=np.zeros(len(unique),'i4');last=np.zeros(len(unique),'i4')-1;prev=np.zeros((len(unique),5),'f4');oldpos=np.full(len(unique),-1,'i4');oldsize=np.zeros(len(unique),'i4');queried=0;rows=0;source_end=0
    for k in range(512):
        p=ROOT/'train'/f'{k:03d}';get=lambda key:np.load(p/(key+'.npy'),mmap_mode='r')
        uid=get('uid');ts=get('timestamp');source_end=max(source_end,int(ts.max()))
        feeds=np.flatnonzero(np.isin(uid,positive_uid))
        if not len(feeds):continue
        offsets=get('offset');ii=get('iid');fields=get('x');pp=get('pos')
        queried+=len(feeds)
        for j in feeds:
            sl=slice(offsets[j],offsets[j+1]);q=pack(np.full(sl.stop-sl.start,uid[j]),ii[sl]);rows+=len(q);ix=np.searchsorted(unique,q);valid=(ix<len(unique))&(unique[ix.clip(0,len(unique)-1)]==q)
            if not valid.any():continue
            ix=ix[valid];pos=np.flatnonzero(valid)+sl.start;np.add.at(counts,ix,1)
            newer=ts[j]>last[ix];prev[ix[newer]]=fields[pos[newer]];last[ix[newer]]=ts[j];oldpos[ix[newer]]=pp[pos[newer]];oldsize[ix[newer]]=sl.stop-sl.start
    assert source_end<t.min()
    active=(u>0)&(unique[lookup]==pairs)&(counts[lookup]>0)
    old=prev[lookup]
    result={'training_source_feeds_with_official_val_uid':queried,'historical_candidate_rows_on_those_feeds':rows,
            'distinct_repeated_buyer_item':int((counts>0).sum()),'official_rows_with_exact_past_buyer_item':int(active.sum()),'latest_source_timestamp':source_end,'earliest_official':int(t.min()),'waves':{}}
    for tag,sel in masks.items():
        m=np.repeat(sel,np.diff(off));aa=active&m
        cand=base.copy();cand[aa&(y==1)]=base.max()+1;cand[aa&(y==0)]=base.min()-1
        bref=assess(base[m],f[m],item[m],y[m]);oracle=assess(cand[m],f[m],item[m],y[m])
        result['waves'][tag]={'slates':int(sel.sum()),'supported_rows':int(aa.sum()),'supported_positives':int(y[aa].sum()),
                              'supported_feeds':len(np.unique(f[aa])),'ideal_if_moving_supported_to_top_or_bottom':float((oracle['ndcg']-bref['ndcg']).mean()),
                              'mean_abs_f1_to_f5_change':np.mean(np.abs(x[aa]-old[aa]),axis=0).tolist() if aa.any() else None,
                              'equal_rate_f1_to_f5':(x[aa]==old[aa]).mean(0).tolist() if aa.any() else None}
    np.savez(WORK/'own-observations.npz',row=np.flatnonzero(active),uid=u[active],item=item[active],current=x[active],own=old[active],time=last[lookup[active]],position=oldpos[lookup[active]],size=oldsize[lookup[active]])
    save('own_repeats',result)


if __name__=='__main__':main()
