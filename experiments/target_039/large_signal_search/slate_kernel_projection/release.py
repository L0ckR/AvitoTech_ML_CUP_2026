"""Produce a research-only copy of Public with disjoint within-slate scores exchanged."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import polars as pl

from ...learner.fit import TEMPLATE
from evaluate import write_submission
from ..forecast_state_full.data import states
from ..sequential_transducer.data import RAW
from ..exact_covisits.recent.release import HERE as PUBLIC
from .stage import COMMON,CONDITIONAL,HERE,WORK,embeddings,rows_for_feed,save

KEYS=['feed_id','item_id']
FILE='submission-covisits-kernel-conditional-pairs.parquet'
OVERLAY_FILE='submission-covisits-graph-order-120plus-kernel-pairs.parquet'
LONG=HERE.parent/'metric_calibrated_training'/'long_release'


def recipe(kind):
    if kind=='public':return PUBLIC,FILE,'submission','test-exchanged.npz'
    if kind=='overlay':return LONG,OVERLAY_FILE,'overlay-submission','overlay-exchanged.npz'
    raise ValueError(kind)


def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def pack(frame):
    d={'feed':frame['feed_id'].to_numpy(),'user':states(frame)}
    n=frame['item_id'].list.len().to_numpy()
    d['offset']=np.r_[np.int64(0),np.cumsum(n,dtype='i8')]
    for k,c in [('item','item_id'),('cand_idx','item_id__embedding_idx'),('cat','category_id')]:
        d[k]=frame[c].explode().to_numpy()
    hlen=frame['history__category_id'].list.len().to_numpy().astype('i4')
    assert hlen.max()<=256
    d['hist_n']=hlen
    for k,c,typ in [('hist_idx','history__item_id__embedding_idx','i4'),('hcat','history__category_id','i1')]:
        d[k]=np.full((len(frame),int(hlen.max())), -1,dtype=typ)
        for j,h in enumerate(frame[c].to_list()):
            assert len(h)==hlen[j]
            d[k][j,:len(h)]=h
    return d


def keys(f,i):
    assert f.min()>=0 and i.min()>=0
    return f.astype('u8')<<np.uint64(32)|i.astype('u8')


def main(kind='public'):
    folder,file,receipt,exchanged=recipe(kind)
    pp=json.loads((folder/'submission.json').read_text());parent=folder/pp['file']
    original=pl.read_parquet(parent);template=pl.read_parquet(TEMPLATE)
    assert sha(parent)==pp['sha256'] and original.select(KEYS).equals(template.select(KEYS))
    assert original.schema==template.schema
    frame=original.sort(KEYS)
    f,i,base=(frame[k].to_numpy() for k in [*KEYS,'score'])
    packed=keys(f,i);assert np.all(packed[1:]>packed[:-1])
    fit=json.loads((HERE/'fit.json').read_text());weights=fit['arms']
    a0=np.asarray(weights['full']['coef'][:len(COMMON)])-np.asarray(weights['common']['coef'])
    a1=np.asarray(weights['full']['coef'][len(COMMON):])
    alpha=json.loads((HERE/'pairs.json').read_text())['protected_pair_weights']['conditional']
    assert alpha==.125
    scale=fit['scales']['conditional'];table=embeddings(RAW['test'])
    used=np.zeros(len(f),'u1');signal=np.zeros(len(f),'f8');pairs=[];slates=0
    cols=['feed_id','item_id','item_id__embedding_idx','category_id','user_embedding','history__item_id__embedding_idx','history__category_id']
    with ThreadPoolExecutor(max_workers=3) as pool:
        for layer,path in enumerate(sorted((RAW['test']/'impressions').glob('*.parquet'))):
            d=pack(pl.read_parquet(path,columns=cols))
            df=np.repeat(d['feed'],np.diff(d['offset']));di=d['item'];packed_batch=keys(df,di)
            ix=np.searchsorted(packed,packed_batch);np.testing.assert_array_equal(packed[ix],packed_batch)
            assert not used[ix].any() and np.unique(ix).size==len(ix)
            used[ix]=1;slates+=len(d['feed'])
            for j,(x,ppairs,_) in enumerate(pool.map(lambda s:rows_for_feed(d,table,s,base,ix),range(len(d['feed'])))):
                sl=ix[d['offset'][j]:d['offset'][j+1]];D=len(COMMON);E=len(CONDITIONAL)
                delta=x[:,:D]@a0+x[:,D:D+E]@a1
                signal[sl]=delta-delta.mean()
                pairs.extend(ppairs)
            if layer%16==0:print('test shards',layer+1,flush=True)
    assert used.all() and np.isfinite(signal).all() and slates==np.unique(f).size
    pair=np.asarray(pairs,'i4');aa,bb=pair.T
    assert len(np.unique(pair))==pair.size and np.all(f[aa]==f[bb])
    ds=base[aa]-base[bb]
    flip=ds*(ds+alpha*scale*(signal[aa]-signal[bb]))<0
    a,b=aa[flip],bb[flip]
    out=base.copy();out[a]=base[b];out[b]=base[a]
    eligible=np.zeros(len(base),bool);eligible[a]=eligible[b]=True
    assert np.array_equal(base[~eligible].view('u4'),out[~eligible].view('u4'))
    assert np.array_equal(out[a].view('u4'),base[b].view('u4')) and np.array_equal(out[b].view('u4'),base[a].view('u4'))
    assert np.sum(out!=base)==2*len(a) and np.isfinite(out).all()
    np.savez(WORK/exchanged,a=a,b=b,feed=f[a],item_a=i[a],item_b=i[b])
    orig_order=np.lexsort((i,-base,f));new_order=np.lexsort((i,-out,f))
    rank=np.empty(len(f),'i4'); rank[orig_order]=np.arange(len(f))
    assert abs(rank[a]-rank[b]).max()<=10
    # Exact score multisets and absolute rank slots follow feed by feed. Tied-score
    # blocks are allowed by the schema, so also measure actual changes under ID tie breaks.
    assert np.array_equal(out[new_order].view('u4'),base[orig_order].view('u4'))
    top0=np.r_[True,f[orig_order][1:]!=f[orig_order][:-1]]
    in_pair=np.zeros(len(base),bool);in_pair[a]=in_pair[b]=True
    outside_rank=int(np.sum((orig_order!=new_order)&~in_pair[orig_order]))
    tops=int(np.sum((orig_order!=new_order)&top0))
    temp=HERE/(file+'.partial')
    work=frame.with_columns(pl.Series('score',out));write_submission(work,TEMPLATE,temp)
    check=pl.read_parquet(temp);assert check.schema==template.schema and check.select(KEYS).equals(template.select(KEYS))
    np.testing.assert_array_equal(check.sort(KEYS)['score'].to_numpy().view('u4'),out.view('u4'))
    os.replace(temp,HERE/file)
    extra={}
    if kind=='overlay':
        direct=pl.read_parquet(HERE/FILE).sort(KEYS)['score'].to_numpy()
        ff,counts=np.unique(f,return_counts=True);short=np.repeat(counts<120,counts)
        np.testing.assert_array_equal(direct[short].view('u4'),out[short].view('u4'))
        extra={'short_rows_bitwise_equal_to_direct':int(short.sum()),'short_feeds_bitwise_equal_to_direct':int((counts<120).sum()),'direct_sha256':sha(HERE/FILE),'parent_verified_public':None,'public_ancestor':.3727161009}
    else:
        extra={'parent_verified_public':.3727161009}
    save(receipt,dict(file=file,sha256=sha(HERE/file),parent_file=pp['file'],**extra,
         parent_sha256=sha(parent),template_sha256=sha(TEMPLATE),fit_sha256=sha(HERE/'fit.json'),fitted_slates=5006,
         alpha=alpha,scale=scale,rows=len(f),feeds=slates,selected_pairs=len(pairs),swaps=len(a),
         changed_rows=2*len(a),changed_feeds=int(len(np.unique(f[a]))),changed_top1=tops,max_base_rank_gap=int(abs(rank[a]-rank[b]).max()),
         bitwise_unchanged_rows=int((out.view('u4')==base.view('u4')).sum()),other_items_shifted_due_to_score_ties=outside_rank,
         official_order_exact=True,within_feed_score_multisets_equal=True,all_scores_finite=True,external_submission=False))
    print('Saved',HERE/file,sha(HERE/file),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--parent',choices=('public','overlay'),default='public')
    main(parser.parse_args().parent)
