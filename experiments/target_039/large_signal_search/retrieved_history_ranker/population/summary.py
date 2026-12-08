"""Measure support and positive rank in complete feeds using the frozen source graph."""
import json
from collections import defaultdict
import numpy as np

from .build import HERE, WORK, ORIGIN, WIDTH, arr, atomic_json
from .features import NAMES, cache_path
from ...sequential_transducer.data import parts


def summarize(split, pool):
    groups={}
    def state(): return dict(feeds=0,rows=0,positives=0,number_within_window0=0,
            support=np.zeros((6,3),np.int64),rank_sum=np.zeros(3),rank_pos_sum=np.zeros(3),
            atleast_one=np.zeros(3,np.int64))
    for part in pool:
        part=int(part); f=np.load(cache_path(split,part),mmap_mode='r'); y=arr(split,part,'target')>0
        n=arr(split,part,'size');o=arr(split,part,'offset');clock=arr(split,part,'timestamp');
        k=np.add.reduceat(y.astype('i4'),o[:-1]);assert np.all(k>0)
        day=(clock.astype('i8')-ORIGIN)//86400
        support=f[:,[0,1,6,7,8,9]]>0;positive_rank=f[:,3:6].astype('f4')*y[:,None]
        pr=np.add.reduceat(positive_rank,o[:-1],axis=0)/k[:,None];has=np.logical_or.reduceat(support,o[:-1],axis=0)
        inside=np.logical_or.reduceat(support&y[:,None],o[:-1],axis=0)
        count=np.add.reduceat(support.astype('i4'),o[:-1],axis=0)
        poscount=np.add.reduceat((support&y[:,None]).astype('i4'),o[:-1],axis=0)
        empty=(clock.astype('i8')-ORIGIN)//WIDTH<1
        exposure_sequences=np.column_stack([np.minimum.reduceat(f[:,i],o[:-1])<np.maximum.reduceat(f[:,i],o[:-1]) for i in range(3)])
        for key,take in [('all',np.ones(len(n),bool)),('first_day',day==0),('days_1_to_6',(day>=1)&(day<7)),('day_7plus',day>=7)]:
            if not np.any(take):continue
            a=groups.setdefault(key,state());a['feeds']+=int(take.sum());a['rows']+=int(n[take].sum());a['positives']+=int(k[take].sum())
            a['number_within_window0']+=int(empty[take].sum());a['rank_sum']+=pr[take].sum(0)
            a['rank_pos_sum']+=(pr[take]*k[take,None]).sum(0);a['atleast_one']+=exposure_sequences[take].sum(0)
            a['support']+=np.column_stack([count[take].sum(0),poscount[take].sum(0),has[take].sum(0)])
    result={}
    for name,a in groups.items():
        result[name]={k:v for k,v in a.items() if isinstance(v,int)}
        result[name]['distinct_values_within_feed']=a['atleast_one'].tolist()
        result[name]['positive_mean_percentile_equal_feed']=(a['rank_sum']/a['feeds']).tolist()
        result[name]['positive_mean_percentile_equal_positive']=(a['rank_pos_sum']/a['positives']).tolist()
        result[name]['support']={k:dict(rows=int(v[0]),positives=int(v[1]),feeds=int(v[2])) for k,v in zip(
            ('history','shown','co_1_4','co_5_32','co_33plus','co_any'),a['support'])}
    return result


def main():
    pool=np.random.default_rng(51762).permutation(parts('train'))[:64]
    result={r:json.loads((WORK/f'{r}.json').read_text()) for r in ('history','shown')}
    result.update(train64=summarize('train',pool),val=summarize('val',parts('val')),training_pool=pool.tolist(),fields=NAMES)
    atomic_json(HERE/'coverage.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
