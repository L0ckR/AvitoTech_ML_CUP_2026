"""Evaluate the early epoch-two snapshots with a fixed release recipe."""
import argparse
from dataclasses import replace
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
import polars as pl
import torch

from . import collect as cap
from .. import evaluate as averaging, forecast, stream
from ..category_blend import input as parents
from ... import evaluate as ev, seed_pool, train
from ...performance_audit.source_holdout import compact, score as reference


def read(path):
    return json.loads(path.read_text())


def ensemble(step):
    models={};sources={}
    receipt=read(cap.HERE/'collection.json') if step==cap.END else parents.release_receipts()[1]
    for seed in cap.first.SEEDS:
        path=cap.path(seed) if step==cap.END else stream.bundle(seed,512)
        source=ev.sha(path)
        if step==cap.END and source!=receipt['model_bundles'][str(seed)]:raise ValueError('Window lineage mismatch')
        state=torch.load(path,map_location='cpu',weights_only=True)
        base,_=cap.graph.load_source_graph(seed,128,'cpu')
        if (len(state['sources'])!=32 or len(set(state['sources']))!=32 or state['index']!=step
                or state['recipe']['model_config']!=base.config.to_dict()):raise ValueError('Incomplete graph average')
        base.load_state_dict(state['mean']);models[f'mean{seed}']=base.eval();sources[str(seed)]=source
    return models,sources


def pool(frame,off):
    return averaging.raw_model({k:frame[k].to_numpy() for k in ('mean42','mean666')},'mean','pool',off)


@torch.inference_mode()
def source_holdout(models,step):
    out=cap.WORK/f'held-{step}.parquet'
    roster=compact.ROSTER
    with np.load(roster) as r:keep=r['primary']; strict=r['reliable']&(r['p_random']>=.8);feed_ids=r['feed_id']
    sh,block,lut,g=compact.prepared();np.testing.assert_array_equal(sh.feed,feed_ids)
    convert=compact.convert(reference.blind(block),g);sent={k:np.full(len(sh.iid),np.nan,'f4') for k in models}
    for ids in train.batches(sh,np.arange(len(sh)),64,np.random.default_rng(99),False):
        if not keep[ids].any():continue
        batch=replace(convert(ids,lut),target=None,position=None,domain_mix=None)
        dense=next(iter(models.values())).dense_features(batch);mask=batch.candidate_mask;rows=batch.candidate_row[mask].numpy()
        with torch.autocast('cpu',dtype=torch.bfloat16):
            for k,m in models.items():sent[k][rows]=m(batch,dense)[mask].float().numpy()
    chose=np.repeat(keep,sh.size)
    frame=pl.DataFrame(dict(feed_id=np.repeat(sh.feed,sh.size)[chose],item_id=sh.iid[chose],**{k:v[chose] for k,v in sent.items()})).sort(ev.KEY)
    if not np.isfinite(frame.select(list(models)).to_numpy()).all():raise ValueError('Incomplete held forecast')
    with np.load(compact.TRUTH) as t:truth=pl.DataFrame(dict(feed_id=t['f'],item_id=t['i'],target=t['y']))
    truth=truth.join(frame.select(ev.KEY),on=ev.KEY,how='semi').sort(ev.KEY)
    graph=pl.read_parquet(compact.WORK/'scores.parquet').join(frame.select(ev.KEY),on=ev.KEY,how='semi').sort(ev.KEY)
    if not (frame.select(ev.KEY).equals(truth.select(ev.KEY)) and frame.select(ev.KEY).equals(graph.select(ev.KEY))):raise ValueError('Held forecast keys differ')
    f,i,y=(truth[k].to_numpy() for k in ('feed_id','item_id','target'))
    off=np.r_[0,np.flatnonzero(f[1:]!=f[:-1])+1,len(f)];v=pool(frame,off);base=graph['meanpool_512'].to_numpy()
    if step==512:
        for k in models:np.testing.assert_array_equal(frame[k].to_numpy().view('u4'),graph[f'{k}_512'].to_numpy().view('u4'))
        np.testing.assert_array_equal(v.view('u4'),base.view('u4'))
    results={};judge=ev.official_scorer()
    for group,ids in [('primary',feed_ids[keep]),('strict',feed_ids[strict])]:
        take=np.isin(f,ids); a,b=(ev.assess(x[take],f[take],i[take],y[take],judge) for x in (v,base));ref=read(compact.HERE/'results.json')['out'][group]
        np.testing.assert_allclose(b['summary']['ndcg'],ref['ndcg']['meanpool_512'],atol=1e-12,rtol=0)
        results[group]=dict(feeds=len(ids),new=a['summary']['ndcg'],old=b['summary']['ndcg'],**ev.compare(a,b,y[take]))
    frame.write_parquet(out);ev.write_report(cap.HERE/f'held-{step}.json',dict(waves=results,rows=len(frame),sha=ev.sha(out),source_sha=ev.sha(roster)))
    return results['primary']['delta']


def official(split,step,models,sources):
    path=cap.WORK/f'{split}-{step}.parquet';card=path.with_suffix('.json');keys,off=seed_pool.canonical(split)
    if card.exists():
        c=read(card)
        if c['sha']!=ev.sha(path) or c['sources']!=sources:raise ValueError('Forecast inputs changed')
        frame=pl.read_parquet(path)
    else:
        # Same numerical backend and seed/shard packing as the issued stage-512 predictions.
        torch.set_num_threads(3);bank=train.get_bank(split,'mmap','cpu');rng=np.random.default_rng(99);frames=[]
        for p in train.parts(split):
            frames.append(forecast.predict_shard(split,p,models,bank,rng))
        frame=pl.concat(frames).sort(ev.KEY)
        if not frame.select(ev.KEY).cast(keys.schema).equals(keys) or not np.isfinite(frame.select(list(models)).to_numpy()).all():raise ValueError('Invalid official predictions')
        tmp=path.with_suffix('.partial');frame.write_parquet(tmp);tmp.replace(path)
        ev.write_report(card,dict(sha=ev.sha(path),sources=sources,feeds=len(off)-1,rows=len(keys),threads=3))
    return pool(frame,off)


def report(step):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');models,sources=ensemble(step)
    held=source_holdout(models,step)
    if step==512:return
    graph=official('val',step,models,sources);d,kernel,_,old,_=parents.load_val();off=d['off'];new=parents.issued_half(kernel,graph,off)
    c,k,_,s,_=parents.load_cal();ix=np.repeat(d['cal'],np.diff(off));refs=ev.official_scorer()
    cand_cal=parents.issued_half(k,graph[ix],c['off']);cal=[ev.assess(x,c['f'],c['i'],c['y'],refs)['summary']['ndcg'] for x in (s,cand_cal)]
    solo=ev.assess(graph,d['f'],d['i'],d['y'],refs)['summary']['ndcg'];waveout={}
    counts=pl.read_parquet(cap.HERE.parent/'segment_gap/count-segments.parquet').sort('feed_id');np.testing.assert_array_equal(counts['feed_id'].to_numpy(),d['f'][off[:-1]])
    hist=counts['highest_positive_history_count'].to_numpy()
    for name in ('early','late'):
        mask=d[name];items=np.repeat(mask,np.diff(off));y=d['y'][items]
        a,b=(ev.assess(x[items],d['f'][items],d['i'][items],y,refs) for x in (new,old))
        delta=a['ndcg']-b['ndcg'];r=hist[mask];waveout[name]=dict(ndcg=a['summary']['ndcg'],old=b['summary']['ndcg'],
                    rare_positive_delta=delta[(r>=1)&(r<=10)].mean(),**ev.compare(a,b,y))
    eligible=held>0 and all(v['delta']>0 for v in waveout.values())
    ev.write_report(cap.HERE/'validation.json',dict(step=step,held_delta=held,standalone=solo,cal_old_new=cal,waves=waveout,eligible=eligible,
              source_val=ev.sha(cap.WORK/f'val-{step}.parquet'),sources=sources))
    if eligible:
        g=official('test',step,models,sources);dt,k,_,_,_=parents.load_test();v=parents.issued_half(k,g,dt['off'])
        template=pl.read_parquet(ev.TEMPLATE);table=template.with_columns(pl.Series('score',v[dt['template_order']]).cast(template.schema['score']))
        path=cap.HERE/f'submission-graph-mean-pool-{step}.parquet'
        with TemporaryDirectory(dir=cap.HERE) as temp:
            draft=Path(temp)/'out.parquet';table.write_parquet(draft);back=pl.read_parquet(draft)
            if not np.isfinite(v).all() or not back.equals(table) or not back.select(ev.KEY).equals(template.select(ev.KEY)) or back.schema!=template.schema:raise ValueError('Invalid test release')
            draft.replace(path)
        ev.write_report(cap.HERE/'release.json',dict(sha=ev.sha(path),validation_sha=ev.sha(cap.HERE/'validation.json'),feeds=len(dt['off'])-1,rows=len(table),public=None))
    print('Second epoch',held,solo,{k:v['delta'] for k,v in waveout.items()},eligible,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--replay',action='store_true');args=parser.parse_args()
    if not args.replay:
        while not (cap.HERE/'collection.json').exists():
            with (cap.WORK/'capture.lock').open('a') as held:
                try:fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:raise RuntimeError('Collection stopped before committing both source windows')
            sleep(5)
    report(512 if args.replay else cap.END)
