"""Re-align three raw parquet snapshots and verify keys, ordered edge, indices and preceding events."""
import numpy as np
import polars as pl

from ....data.raw_replay import alignment
from ....data.stage import HIST,write
from .....sequential_transducer.stage import inventory
from .stage import WORK,HERE


def verify_occurrence(menu,obs,old,new,side,added,overlap,slot,d,i):
    item=int(d[side+'_item'][i]); j=d[side+'_slot'][i]
    assert menu['item_id'][j]==item and menu['target'][j]==1 and menu['item_id'].count(item)==1
    assert menu['pos'][j]==d[side+'_position'][i] and menu['item_id__embedding_idx'][j]==d[side+'_idx'][i]
    assert [x[0] for x in new[:added]].count(item)==1
    assert all(x[0]!=item for x in old+new[added+overlap:])
    assert new[slot]==(item,menu['category_id'][j],d[side+'_type'][i],d[side+'_source'][i])
    return new[slot]


def main():
    rng=np.random.default_rng(920413); packs={}; cases=[]
    for tag in ('between','within'):
        d=dict(np.load(WORK/(tag+'.npz')));packs[tag]=d
        filters=[d['split']==1,d['split']==2,d['strict']==1,d['left_event_slot']>=128,d['history_len']<32]
        if tag=='between': filters.extend([~d['exclusive'],d['exclusive']])
        for cond in filters:
            rows=np.flatnonzero(cond)
            cases.extend((tag,int(i)) for i in rng.choice(rows,min(len(rows),6),replace=False))
    cases=sorted(set(cases)); pids=set(); fids=set()
    for tag,i in cases:
        d=packs[tag]
        for m in range(3):
            pids.add(d[f'part{m}'][i]); fids.add(d[f's{m}'][i])
    files=inventory('train')
    columns=['feed_id','timestamp','user_id','item_id','item_id__embedding_idx','category_id','pos','target','history__item_id__embedding_idx',*HIST]
    raw=(pl.scan_parquet([str(files[p]) for p in pids]).select(columns)
         .filter(pl.col('feed_id').is_in(pl.Series(list(fids),dtype=pl.Int32).implode())).collect())
    use={d['feed_id']:d for d in raw.to_dicts()}; prior_verified=0
    for tag,i in cases:
        d=packs[tag];m0,m1,m2=[use[d[f's{k}'][i]] for k in range(3)]
        assert m0['user_id']==m1['user_id']==m2['user_id']==d['uid'][i]
        for k,m in enumerate((m0,m1,m2)):assert m['timestamp']==d[f't{k}'][i]
        h0,h1,h2=[list(zip(*(m[k] for k in HIST))) for m in (m0,m1,m2)]
        status,add,overlap=alignment(h1,h2,True);assert status==1
        old,young=d['left_event_slot'][i],d['right_event_slot'][i]
        assert old==young+1
        verify_occurrence(m1,m2,h1,h2,'right',add,overlap,young,d,i)
        if tag=='between':
            st,add0,overlap0=alignment(h0,h1,True);assert st==1
            x=verify_occurrence(m0,m1,h0,h1,'left',add0,overlap0,0,d,i)
            assert h2[old]==x and young==add-1 and old==add
            assert (d['A_in_second_menu'][i],d['B_in_first_menu'][i])==(x[0] in m1['item_id'],h2[young][0] in m0['item_id'])
            assert d['strict'][i]==(alignment(h0,h1,False)[0]==1 and alignment(h1,h2,False)[0]==1)
        else:
            verify_occurrence(m1,m2,h1,h2,'left',add,overlap,old,d,i)
            assert m0['feed_id']==m1['feed_id']
        vi=m2['history__item_id__embedding_idx']
        assert vi[old]==d['left_history_idx'][i] and vi[young]==d['right_history_idx'][i]
        prev=h2[old+1:old+33]; count=len(prev); assert count==d['history_len'][i]
        for k,key in enumerate(('item','cat','type','source')):
            np.testing.assert_array_equal([e[k] for e in prev],d['history_'+key][i,:count])
        np.testing.assert_array_equal(vi[old+1:old+33],d['history_idx'][i,:count])
        assert np.all(d['history_idx'][i,count:]==-1)
        prior_verified+=count
    result=dict(source_files=len(pids),raw_snapshots=len(fids),between=sum(t=='between' for t,i in cases),
                within=sum(t=='within' for t,i in cases),preceding_events_verified=prior_verified,discrepancies=0)
    print(result,flush=True);write(HERE/'raw-replay.json',result)
if __name__=='__main__':main()
