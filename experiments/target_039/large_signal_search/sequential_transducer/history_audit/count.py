"""Count the exact dense masks on stored newest-first histories, before any update."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..data import ROOT, parts


HERE = Path(__file__).resolve().parent


def load(split,k,name):
    return np.load(ROOT/split/f'{k:03d}'/(name+'.npy'),mmap_mode='r')


def masks(idx, hlen):
    # q = older history token, a = its next event and b = four events later than a.
    real = np.arange(idx.shape[1]-1)[None,:]+1 < hlen[:,None]
    known = (idx[:,1:]>=0)&(idx[:,:-1]>=0)&real
    transition = known & (idx[:,1:] != idx[:,:-1])
    later_known = transition[:,4:] & (idx[:,:-5]>=0)
    proper = later_known & (idx[:,:-5] != idx[:,4:-1]) & (idx[:,:-5] != idx[:,5:])
    return real,known,transition,later_known,proper


def stats(hist):
    groups=np.arange(len(hist)); cdf=hist.cumsum()
    return dict(total=int(hist@ groups),feeds=int(cdf[-1]),nonzero=int(cdf[-1]-hist[0]),
                mean=float(hist@groups/cdf[-1]),
                per_feed_quantiles={str(q):int(np.searchsorted(cdf,q*cdf[-1],side='left'))
                                    for q in (.1,.25,.5,.75,.9,.99)},histogram=hist.tolist())


def main():
    u=np.unique(np.concatenate([load('val',k,'uid') for k in parts('val')]))
    excluded=u[u>0]
    count=Counter();hist={k:np.zeros(129,'i8') for k in ['history','adjacent','within','within_same_category']}
    buyers={key:[] for key in ['all_known','with_within','with_within_same_category']}
    snap={}
    assert len(parts('train'))==512
    for k in range(512):
        uid=load('train',k,'uid');mask=~np.isin(uid,excluded)
        h=load('train',k,'hlen')[mask].astype('i4')
        idx=load('train',k,'hidx')[mask];cat=load('train',k,'hcat')[mask];item=load('train',k,'hid')[mask]
        real,known,adj,future,same=masks(idx,h)
        sc=same & (cat[:,4:-1]==cat[:,:-5])
        eligible_uid=uid[mask]
        identified=eligible_uid>0
        for name,ok in [('all_known',identified),('with_within',identified&same.any(1)),
                        ('with_within_same_category',identified&sc.any(1))]:
            buyers[name].append(np.unique(eligible_uid[ok]))
        count.update(dict(input_feeds=len(mask),excluded_feeds=int((~mask).sum()),feeds=len(h),
                          anonymous_feeds=int((uid[mask]<=0).sum()),events=int(h.sum()),adjacent_slots=int(real.sum()),
                          adjacent_both_vectors=int(known.sum()),adjacent_repeat_known=int((known&~adj).sum()),
                          adjacent_distinct=int(adj.sum()),adjacent_eligible_but_identical_raw_item=int((adj&(item[:,1:]==item[:,:-1])).sum()),
                          later_vector_and_eligible_adjacent=int(future.sum()),later_repeat_target=int((future&(idx[:,4:-1]==idx[:,:-5])).sum()),
                          later_repeat_current=int((future&(idx[:,5:]==idx[:,:-5])).sum()),within_eligible=int(same.sum()),
                          within_same_alternative_category=int(sc.sum()),
                          within_all_three_same_category=int((sc&(cat[:,5:]==cat[:,4:-1])).sum()),
                          within_all_known_buyer=int(same[uid[mask]>0].sum()),
                          within_raw_ids_not_all_distinct=int((same & ((item[:,5:]==item[:,4:-1]) | (item[:,5:]==item[:,:-5]) |
                                                                    (item[:,4:-1]==item[:,:-5]))).sum())))
        for name,x in [('history',h),('adjacent',adj.sum(1)),('within',same.sum(1)),('within_same_category',sc.sum(1))]:
            hist[name]+=np.bincount(x,minlength=129)
        if k+1 in (16,128,512):
            snap[str(k+1)]={'counts':dict(count),'distribution':{key:stats(v) for key,v in hist.items()},
                            'distinct_identified_buyers':{name:len(np.unique(np.concatenate(arrays))) for name,arrays in buyers.items()}}
    assert count['feeds']==3144052 and count['events']==348880705
    out={'train_shards':512,'transition_granularity':'Occurrences per snapshot, not deduplicated across repeated train snapshots.',
         'excluded_known_val_uids':len(excluded),'milestones':snap}
    (HERE/'volume.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(count)))


if __name__=='__main__': main()
