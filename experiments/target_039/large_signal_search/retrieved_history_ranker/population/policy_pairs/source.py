"""Align the previously fixed near-position, within-category pairs with graph inputs."""
import json
import numpy as np

from ..build import WORK, ORIGIN, WIDTH, arr, atomic_json
from ..features import cache_path
from ...domain import exploration
from ....sequential_transducer.data import Shard, parts
from ....supervised_item_identity.dataset import CACHE

CUT=1789689600
OUT=WORK/'policy-pairs'; OUT.mkdir(parents=True,exist_ok=True)


def key(local, pos, item):
    return (local.astype('i8')<<43)|(pos.astype('i8')<<27)|item.astype('i8')


def main():
    archive={k:np.load(CACHE/(k+'.npy'),mmap_mode='r') for k in ['ctx','pos','neg','ipos','ineg','feed','uid','time','size']}
    source_feed=archive['feed'][archive['ctx']]; pool=np.random.default_rng(51762).permutation(parts('train'))[:64]
    by_feed=np.full(max(int(source_feed.max()),*(int(arr('train',int(k),'feed').max()) for k in pool))+1,-1,'i2')
    local=np.empty(len(by_feed),'i2')
    for k in pool:
        feeds=arr('train',int(k),'feed');by_feed[feeds]=k;local[feeds]=np.arange(len(feeds),dtype='i2')
    choose=by_feed[source_feed]; mask=choose>=0; pair_rows=np.flatnonzero(mask)
    accepted=pair_rows[np.argsort(choose[pair_rows],kind='stable')];sections=np.split(accepted,np.flatnonzero(np.diff(choose[accepted]))+1)
    chunks={};banned=np.load('/tmp/avito-production-budget-audit/excluded.npy')
    seen_early=np.load(CACHE/'early-buyers.npy'); banned_set=np.zeros(1<<22,dtype=bool);banned_set[seen_early]=True
    for rows in sections:
        part=int(choose[rows[0]]);s=Shard('train',part);graph=np.load(cache_path('train',part),mmap_mode='r');p=exploration(s)
        f=source_feed[rows];idx=local[f].astype('i4');own=s.uid[idx];t=s.timestamp[idx]; gate=(t<CUT)|~banned_set[own]
        rows=rows[gate];idx=idx[gate];f=f[gate];own=own[gate];t=t[gate]
        assert (own>0).all() and not np.isin(own,banned).any()
        np.testing.assert_array_equal(f,s.feed[idx]);np.testing.assert_array_equal(own,archive['uid'][archive['ctx'][rows]])
        np.testing.assert_array_equal(t,archive['time'][archive['ctx'][rows]])
        native_key=key(np.repeat(np.arange(len(s),dtype='i4'),s.size),s.pos,s.iid);order=np.argsort(native_key);lookup=native_key[order]
        def locate(item,positions):
            needle=key(idx,archive[positions][rows],archive[item][rows]);a=order[np.searchsorted(lookup,needle)]
            np.testing.assert_array_equal(native_key[a],needle);return a
        a=locate('pos','ipos');b=locate('neg','ineg');assert np.all(s.target[a]==1) and np.all(s.target[b]==0)
        np.testing.assert_array_equal(s.cat[a],s.cat[b]);n=s.size[idx];pa=s.pos[a].astype('f4');pb=s.pos[b].astype('f4')
        nuisance=np.column_stack((s.x[a]-s.x[b],(s.rank2[a].astype('f4')-s.rank2[b])/(2*n[:,None]),
                    (pa-pb)/n,np.log1p(pa)-np.log1p(pb),1/np.log2(pa+2)-1/np.log2(pb+2)))
        assert np.isfinite(nuisance).all()
        group=dict(rows=rows.astype('i4'),feed=f,uid=own,t=t,n=n,p=p[idx],nd=nuisance.astype('f4'),
                   graph=(graph[a].astype('f4')-graph[b].astype('f4')))
        for name,v in group.items():chunks.setdefault(name,[]).append(v)
    result={k:np.concatenate(ch) for k,ch in chunks.items()};early=result['t']<CUT
    assert not np.intersect1d(result['uid'][early],result['uid'][~early]).size
    np.savez(OUT/'source.npz',**result)
    print('source',len(accepted),len(early),int(early.sum()),int((~early).sum()),len(np.unique(result['feed'])),flush=True)


if __name__=='__main__':main()
