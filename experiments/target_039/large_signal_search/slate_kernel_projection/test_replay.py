"""Reconcile the released score swaps on all test rows with a fresh raw replay of 32 slates."""
import json
import numpy as np
import polars as pl
from .release import FILE,KEYS,PUBLIC,TEMPLATE,WORK,keys,pack,sha,recipe
from .stage import HERE,RAW_VAL,COMMON,CONDITIONAL,rows_for_feed,embeddings,save
from ..sequential_transducer.data import RAW


def main(kind='public'):
    folder,file,receiptname,exchanged=recipe(kind)
    receipt=json.loads((HERE/(receiptname+'.json')).read_text());p=folder/receipt['parent_file']
    parent=pl.read_parquet(p);new=pl.read_parquet(HERE/file);template=pl.read_parquet(TEMPLATE)
    assert parent.select(KEYS).equals(new.select(KEYS)) and template.select(KEYS).equals(new.select(KEYS))
    assert np.isfinite(new['score'].to_numpy()).all()
    par,after=parent.sort(KEYS),new.sort(KEYS)
    f,i,b=(par[k].to_numpy() for k in [*KEYS,'score']);v=after['score'].to_numpy()
    wit=np.load(WORK/exchanged);a,c=wit['a'],wit['b']
    expected=b.copy();expected[a]=b[c];expected[c]=b[a]
    np.testing.assert_array_equal(v.view('u4'),expected.view('u4'))
    assert len(np.unique(np.r_[a,c]))==2*len(a)
    np.testing.assert_array_equal(f[a],f[c]);np.testing.assert_array_equal(i[a],wit['item_a']);np.testing.assert_array_equal(i[c],wit['item_b'])
    public=keys(f,i);fit=json.loads((HERE/'fit.json').read_text())
    w={k:np.asarray(fit['arms'][k]['coef']) for k in ['full','common']}
    ref=embeddings(RAW['test']);cols=['feed_id','user_embedding','item_id','item_id__embedding_idx','category_id','history__item_id__embedding_idx','history__category_id']
    seed=np.random.default_rng(48821)
    parts=sorted((RAW['test']/'impressions').glob('*.parquet'))
    feeds=nr=npairs=0
    for path_idx in seed.choice(len(parts),8,replace=False):
        df=pl.read_parquet(parts[path_idx],columns=cols)
        d=pack(df[seed.choice(len(df),4,replace=False)])
        ff=np.repeat(d['feed'],np.diff(d['offset']));can=np.searchsorted(public,keys(ff,d['item']))
        for j in range(len(d['feed'])):
            x,pairs,_=rows_for_feed(d,ref,j,b,can)
            rows=can[d['offset'][j]:d['offset'][j+1]]
            pp=np.asarray(pairs,'i4').reshape(-1,2);aa,bb=pp.T
            # Use the actual two stored complete models separately and subtract
            # their predictions; the exporter multiplies by differences of weights.
            nx=len(COMMON)
            z=(x[:,:nx+len(CONDITIONAL)].astype('f8')@w['full']-
               x[:,:nx].astype('f8')@w['common'])
            local={int(raw):k for k,raw in enumerate(rows)}
            old=b[aa]-b[bb];delta=np.array([z[local[u]]-z[local[iv]] for u,iv in pp])
            yes=old*(old+.125*fit['scales']['conditional']*delta)<0
            aa,bb=aa[yes],bb[yes]
            check=b[rows].copy()
            for u,iv in zip(aa,bb):check[local[u]]=b[iv];check[local[iv]]=b[u]
            np.testing.assert_array_equal(check.view('u4'),v[rows].view('u4'))
            feeds+=1;nr+=len(rows);npairs+=sum(yes)
    save('test_replay' if kind=='public' else 'overlay_test_replay',dict(template_keys=len(template),all_scores_bitwise_equal_to_exchanges=True,
              sample_raw_feeds=feeds,sample_candidates=nr,sample_recomputed_swaps=int(npairs),
              parquet_sha256=sha(HERE/file),parent_sha256=sha(p)))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--parent',choices=('public','overlay'),default='public')
    main(parser.parse_args().parent)
