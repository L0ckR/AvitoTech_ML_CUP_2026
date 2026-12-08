"""Replay eligibility and raw A/B/C order directly from published parquet snapshots."""
import numpy as np
import polars as pl

from ....sequential_transducer.stage import inventory
from ...data.stage import WORK as LABELS
from .fit import load_source
from .source import WORK, write


def main():
    tab=pl.read_parquet(WORK/'roster.parquet').sort('feed_id')
    source=load_source()
    rng=np.random.default_rng(61053)
    choices=np.concatenate([rng.choice(np.flatnonzero(source['split']==k),size=24,replace=False) for k in (1,2)])
    raw=inventory('train')
    r=np.load(LABELS/'roster.npz')
    order=np.argsort(r['f'])
    doc=order[np.searchsorted(r['f'][order],source['feed'][choices])]
    nxt=r['succ'][doc]
    ids=np.r_[r['f'][doc],r['f'][nxt]]
    parts=np.unique(np.searchsorted(r['starts'][1:],np.r_[doc,nxt],side='right'))
    history=['history__'+k for k in ('item_id','category_id','event_type','event_source')]
    read=pl.scan_parquet([raw[j] for j in parts]).select('feed_id','user_id','timestamp','item_id','target','pos','category_id',*history)
    read=read.filter(pl.col('feed_id').is_in(pl.Series(ids).implode())).collect()
    rows={x['feed_id']:x for x in read.iter_rows(named=True)}
    for k,id0,id1 in zip(choices,r['f'][doc],r['f'][nxt]):
        first,second=rows[int(id0)],rows[int(id1)]
        assert first['timestamp']<second['timestamp'] and first['user_id']==second['user_id']==source['uid'][k]
        old=list(zip(*(first[name] for name in history)));new=list(zip(*(second[name] for name in history)))
        starts=[j for j in range(len(new)-7) if new[j:j+8]==old[:8]]
        assert len(starts)==1
        anchor=starts[0]
        assert new[anchor:anchor+16]==old[:16] and len(old)>=16
        seen=[x[0] for x in new[:anchor]];before={x[0] for x in old};any_new={x[0] for x in new}
        pos=tab['a_slot'][int(k)];neg=tab['b_slot'][int(k)]
        c=int(source['control'][k,0])
        a,b,control=map(int,source['items'][k])
        assert (first['item_id'][pos],first['item_id'][neg],first['item_id'][c])==(a,b,control)
        assert [first['target'][u] for u in (pos,neg,c)]==[1,0,0]
        assert first['category_id'][pos]==first['category_id'][neg]==first['category_id'][c]
        assert abs(first['pos'][c]-first['pos'][neg])<=10
        assert all(first['item_id'].count(item)==1 and item not in before for item in (a,b,control))
        assert seen.count(a)==seen.count(b)==1 and seen.index(a)>seen.index(b) and control not in any_new
    write('raw-replay',dict(roster_feeds=len(choices),raw_snapshots=len(rows),raw_shards=len(parts),
                            actual_credited=len(choices),actual_later_uncredited=len(choices),ordinary_matched_zeros=len(choices)))


if __name__=='__main__':
    main()
