"""Reconstruct a sample of the two witnessed raw item IDs and their opposite supervision."""
import numpy as np
import polars as pl
from ...data.stage import HIST,WORK as PARENT
from ...data.raw_replay import alignment
from ....sequential_transducer.stage import inventory
from ....sequential_transducer.data import ROOT
from .pilot import WORK,writer


def main():
    rng=np.random.default_rng(718435);cases=[];ids=set();parts=set()
    for arm in ('primary','same_event'):
        for tag in ('fit','hold'):
            with np.load(WORK/arm/(tag+'.npz')) as q:
                data={k:q[k] for k in ('feed','uid','shard','local','old_t','new_t','items','positions','observed_type','observed_source','added_order_slots','slots','category')}
            for k in rng.choice(len(data['uid']),10,replace=False):
                d={key:val[k] for key,val in data.items()};part=d['shard'];local=d['local']
                ctx=np.load(PARENT/'anchor16'/f'{part:03d}'/'context.npy',mmap_mode='r')[local]
                later=int(np.load(ROOT/'train'/f'{ctx[0]:03d}'/'feed.npy',mmap_mode='r')[ctx[1]])
                ids.update([int(d['feed']),later]);parts.update([int(part),int(ctx[0])])
                cases.append((arm,tag,d,later))
    paths=inventory('train')
    raw=pl.scan_parquet([str(paths[p]) for p in parts]).select('feed_id','user_id','timestamp','target','pos','category_id','item_id',*HIST)
    frame=raw.filter(pl.col('feed_id').is_in(pl.Series(list(ids),dtype=pl.Int32).implode())).collect()
    lookup={r['feed_id']:r for r in frame.iter_rows(named=True)}
    for arm,side,d,next_feed in cases:
        a,b=lookup[d['feed']],lookup[next_feed]
        assert a['user_id']==b['user_id']==d['uid'] and (a['timestamp'],b['timestamp'])==(d['old_t'],d['new_t'])
        prior,after=(list(zip(*(v[key] for key in HIST))) for v in (a,b))
        code,added,shared=alignment(prior,after,True);assert code==1 and shared>=16
        for j,(slot,hslot) in enumerate(zip(d['slots'],d['added_order_slots'])):
            item=d['items'][j]
            assert a['target'][slot]==1-j and a['item_id'][slot]==item and a['item_id'].count(item)==1
            assert item not in a[HIST[0]] and a['pos'][slot]==d['positions'][j]
            assert hslot<added and sum(e[0]==item for e in after[:added])==1
            assert after[hslot]==(item,a['category_id'][slot],d['observed_type'][j],d['observed_source'][j])
            assert not any(e[0]==item for e in after[added+shared:])
        assert a['category_id'][d['slots'][0]]==a['category_id'][d['slots'][1]]
        assert abs(int(d['positions'][0])-int(d['positions'][1]))<=10
        if arm=='same_event':assert d['observed_type'][0]==d['observed_type'][1] and d['observed_source'][0]==d['observed_source'][1]
    writer('data')('raw-replay',dict(pairs=len(cases),shards=len(parts),raw_impressions=len(frame),checks_per_cohort_and_split=10,mismatches=0))
if __name__=='__main__':main()
