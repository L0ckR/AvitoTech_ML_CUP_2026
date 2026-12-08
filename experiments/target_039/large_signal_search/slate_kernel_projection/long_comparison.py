"""Compare and overlay the fixed pair recipe with the older long-feed reserve, on validation only."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import polars as pl
from ..metric_calibrated_training.long_release import combine as old
from ..target_guided_updates.evaluate import assess,compare,official_scorer
from .pairs import source
from .stage import ARCHIVE,VAL,RAW_VAL,WORK,embeddings,groups,unit,save


def baseline(d):
    data,b,_,_=old.make_baseline()
    np.testing.assert_array_equal(b,d['b'])
    f,i,t=(data[k] for k in ['f','i','t'])
    n=np.diff(d['off']);st=d['off'][:-1];big=np.repeat(n>=120,n)
    keys=pl.read_parquet(old.ORDER_CACHE/'val-keys.parquet')
    np.testing.assert_array_equal(keys['feed_id'],f);np.testing.assert_array_equal(keys['item_id'],i)
    pred=np.load(old.ORDER_CACHE/'val-scores.npz')
    w=old.card(old.ORDER)['weights']
    oscore=old.gate(b,pred['real_random']-pred['real_logged'],st,n,w)
    held=t>old.FIT_END;ff,ii=f[held],i[held];graph=b[held].astype('f8')
    for seed in (42,666):
        src=pl.read_parquet(old.R02/f'seed-{seed}/validation_predictions.parquet').sort(old.KEYS)
        np.testing.assert_array_equal(src['feed_id'],ff);np.testing.assert_array_equal(src['item_id'],ii)
        archive=src['score'].to_numpy()
        alt=np.load(old.GRAPH_CACHE/f'gain-pred-{seed}-real.npy',mmap_mode='r')[held]
        graph+=(old.map_to_archive(alt,archive,ff,ii).astype('f8')-archive)/3.
    outer_graph=np.where(big[held],graph.astype('f4'),b[held])
    out=b.copy();out[held]=old.composed(b[held],outer_graph,oscore[held],big[held],w['base'])
    return out


def new_pairs(d,base,original):
    with np.load(VAL) as z:raw={k:z[k] for k in ('feed','offset','cand_idx','cat','item')}
    ff=np.repeat(raw['feed'],np.diff(raw['offset']));ordered=np.lexsort((raw['item'],ff));canon=np.empty(len(ff),'i4');canon[ordered]=np.arange(len(ff))
    changed=np.flatnonzero(np.logical_or.reduceat(base!=d['b'],d['off'][:-1]))
    ix=np.searchsorted(raw['feed'],d['f'][d['off'][changed]])
    assert np.array_equal(raw['feed'][ix],d['f'][d['off'][changed]])
    oldpairs=original[~np.isin(d['f'][original[:,0]],raw['feed'][ix])]
    table=embeddings(RAW_VAL)
    def get(j):
        a,b=raw['offset'][j:j+2];v=raw['cand_idx'][a:b];vec=unit(table[v.clip(0)]);ok=np.flatnonzero((v>=0)&vec.any(1));vec=vec[ok]
        ii=canon[a:b];o=np.lexsort((raw['item'][a:b],-base[ii]));rank=np.empty(b-a,'i4');rank[o]=np.arange(b-a)
        pair=groups(np.clip(vec@vec.T,-1,1),raw['cat'][a:b][ok],raw['item'][a:b][ok],rank[ok])
        return ii[ok][np.asarray(pair,'i4').reshape(-1,2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups_for_changed=list(pool.map(get,ix))
    pairs=np.concatenate([oldpairs,*groups_for_changed]);assert np.unique(pairs).size==pairs.size
    return pairs


def main():
    with np.load(ARCHIVE) as z:d={k:z[k] for k in ('f','i','y','b','off','fit','cal','early','late')}
    b=d['b'];long=baseline(d);fit=source(d)['conditional'];p=np.load(WORK/'pairs.npy')
    plng=new_pairs(d,long,p)
    def flip(parent,pair):
        a,c=pair.T;diff=parent[a]-parent[c];hit=diff*(diff+.125*(fit[a]-fit[c]))<0
        a,c=a[hit],c[hit];out=parent.copy();out[a]=parent[c];out[c]=parent[a];return out
    models={'current':b,'long':long,'direct':flip(b,p),'overlay':flip(long,plng)}
    note=old.card(old.HERE,'validation.json')
    report={}; n=np.diff(d['off'])
    for name in ('early','late'):
        sel=np.repeat(d[name],n);f=d['f'][sel];i=d['i'][sel];y=d['y'][sel]
        ss={k:assess(v[sel],f,i,y,official_scorer()) for k,v in models.items()}
        rec={k:float(v['ndcg'].mean()) for k,v in ss.items()}
        compare_long={k:compare(v,ss['long'],y) for k,v in ss.items() if k!='long'}
        expected=note['waves'][name]['compared_with']['base']['delta']
        assert abs(rec['long']-rec['current']-expected)<1e-12
        report[name]={'ndcg':rec,'vs_long':compare_long}
    save('long_comparison',dict(rule='Use the original protected 1/8, learned on all lengths. For the validation overlay only, rebuild candidate pairs on the incumbent long-feed score exactly as for the direct Public. No weights refitted.',waves=report))
    print({k:{a:round(e['delta'],8) for a,e in v['vs_long'].items()} for k,v in report.items()},flush=True)


if __name__=='__main__':main()
