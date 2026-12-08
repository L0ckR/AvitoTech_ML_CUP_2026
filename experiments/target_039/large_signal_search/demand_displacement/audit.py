"""Read original parquet for a stratified random sample of reconstructed changes in demand."""
from collections import Counter
import numpy as np
import polars as pl

from .data import SOURCE,WORK,BOOK,write
from ..positive_observability.data.stage import HIST
from ..positive_observability.data.raw_replay import alignment
from ..sequential_transducer.stage import inventory


def mode(meta,book,depth,level):
    tuples=list(zip(meta['history__item_id'][:depth],meta['history__item_id__embedding_idx'][:depth],meta['history__category_id'][:depth]))
    distinct=set();values=[]
    for i,j,c in tuples:
        if i<=0 or not 0<=c<54 or i in distinct:continue
        distinct.add(i);sid=int(book[j]) if j>=0 else -1
        if level=='within_category' and sid<0:continue
        values.append(c if level=='category' else c*64+sid)
    ct=Counter(values)
    if not ct:return -1,set()
    a,n=ct.most_common(1)[0]
    return a if n>=2 else -1,set(values)


def main():
    rng=np.random.default_rng(991813);samples=[];ids=set();parts=set();r=np.load(SOURCE/'roster.npz');start=r['starts']
    for level in ('category','within_category'):
        b=dict(np.load(WORK/(level+'.npz')))
        assert len(b['uid'])==len(np.unique(b['uid']))
        for row in rng.choice(len(b['a']),32,replace=False):
            case={k:v[row] for k,v in b.items()};samples.append((level,case))
            for side in ('old','new'):
                idx=case[side+'_global'];ids.add(case[side+'_feed']);parts.add(int(np.searchsorted(start[1:],idx,side='right')))
    paths=inventory('train');cb=np.load(BOOK/'train-sid.npy',mmap_mode='r')
    raw=(pl.scan_parquet([str(paths[p]) for p in parts]).select('feed_id','user_id','timestamp',*HIST,'history__item_id__embedding_idx')
         .filter(pl.col('feed_id').is_in(pl.Series(list(ids),dtype=pl.Int32).implode())).collect())
    rows={u['feed_id']:u for u in raw.to_dicts()}
    for level,d in samples:
        m0,m1=[rows[d[k+'_feed']] for k in ('old','new')]
        assert m0['user_id']==m1['user_id']==d['uid']
        assert m1['timestamp']==d['t'] and m1['timestamp']-m0['timestamp']==d['gap']
        old,new=[list(zip(*(v[k] for k in HIST))) for v in (m0,m1)]
        code,added,shared=alignment(old,new,True);assert code==1 and added==d['added']
        a,oldtopics=mode(m0,cb,8,level);b,newtopics=mode(m1,cb,min(8,added),level)
        assert (a,b)==(d['a'],d['b']) and a not in newtopics and b not in oldtopics
    write('raw-check',dict(source_shards=len(parts),raw_menus=len(rows),verified_transitions=len(samples),discrepancies=0))
if __name__=='__main__':main()
