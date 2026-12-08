"""Score full menus and qualify F6 with a frozen early dose against the current release."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from . import worker as w
from ... import seed_pool,evaluate as ev
from ...weight_average.category_blend import input as parents


GRID=(0.,1/16,1/8,1/4,1/2)


@torch.inference_mode()
def predict_rows(model, ds, ids, device):
    cfg=w.training.setup(device);model.eval();model.infer_domain=1
    scores=np.full(ds.n_cand if hasattr(ds,'n_cand') else int(ds.M_np.sum()),np.nan,'f4')
    for logical in ds.batches(ids,shuffle=False):
        for micro in w.data.microbatches(ds,logical,cfg.micro_slots,cfg.micro_feeds):
            b=ds.gather(micro)
            for field in ('y','pos','dom'):b.pop(field,None)
            with w.training.amp(device): pred=model(b)
            mask=b['cmask'];rows=b['ci'][mask].cpu().numpy();v=pred[mask].float().cpu().numpy()
            if np.isfinite(scores[rows]).any() or not np.isfinite(v).all():raise ValueError('Invalid native scores')
            scores[rows]=v
    if np.isfinite(scores).sum()!=ds.M_np[ids].sum():raise ValueError('Incomplete selected menus')
    return scores


def network(step,device):
    state=w.packed.load(w.JOB/f'{step}.pt')
    if state['index']!=step or state['recipe']['population_sha']!=ev.sha(w.BASIS) or state['recipe']['seed']!=w.SEED:
        raise ValueError('Wrong F6 checkpoint')
    model=w.f6_model().to(device);model.load_state_dict(state['model']);return model.eval()


def forecast(step,split,device):
    path=w.JOB/f'{step}-{split}.parquet';receipt=path.with_suffix('.json');source=w.JOB/f'{step}.pt'
    keys,_=seed_pool.canonical(split)
    if not receipt.exists():
        model=network(step,device);bank=w.learn.train.vectors(split);frames=[]
        for part in w.learn.train.parts(split):
            sh,ds=w.data.prepare(split,part,bank,device);values=predict_rows(model,ds,np.arange(len(sh)),device)
            frames.append(pl.DataFrame(dict(feed_id=np.repeat(sh.feed,sh.size),item_id=sh.iid,score=values)))
        frame=pl.concat(frames).sort(ev.KEY)
        if not frame.select(ev.KEY).cast(keys.schema).equals(keys):raise ValueError('F6 official keys mismatch')
        tmp=path.with_suffix('.partial');frame.write_parquet(tmp);tmp.replace(path)
        ev.write_report(receipt,dict(ckpt_sha=ev.sha(source),pred_sha=ev.sha(path),rows=len(keys),device=device))
    prev=w.read(receipt)
    if prev['ckpt_sha']!=ev.sha(source) or prev['pred_sha']!=ev.sha(path):raise ValueError('Changed F6 forecasts')
    return ev.keyed_scores(path,keys)


def blend(parent,value,off,weight):
    return ev.mixture(parent,value,ev.standardized(parent,off),ev.standardized(value,off),weight)


def evaluate(step,device):
    logits=forecast(step,'val',device)
    d,_,_,swa,_=parents.load_val();c,_,_,cb,_=parents.load_cal()
    off=d['off']; select=np.repeat(d['cal'],np.diff(off));judge=ev.official_scorer()
    curve=[ev.assess(blend(cb,logits[select],c['off'],wgt),c['f'],c['i'],c['y'],judge)['summary']['ndcg'] for wgt in GRID]
    weight=GRID[int(np.argmax(curve))]; ev.write_report(w.HERE/f'selection-{step}.json',dict(grid=GRID,ndcg=curve,weight=weight,rows=len(c['f'])))
    candidate=blend(swa,logits,off,weight)
    solo=ev.assess(logits,d['f'],d['i'],d['y'],judge);waves={}
    for wave in ('early','late'):
        use=np.repeat(d[wave],np.diff(off));args=d['f'][use],d['i'][use],d['y'][use],judge
        baseline=ev.assess(swa[use],*args);new=ev.assess(candidate[use],*args)
        waves[wave]=dict(parent=baseline['summary']['ndcg'],candidate=new['summary']['ndcg'],single=solo['ndcg'][d[wave]].mean(),**ev.compare(new,baseline,d['y'][use]))
    eligible=weight>0 and min(v['delta'] for v in waves.values())>0
    ev.write_report(w.HERE/f'validation-{step}.json',dict(step=step,standalone=solo['summary']['ndcg'],waves=waves,weight=weight,eligible=eligible,
                   selection_sha=ev.sha(w.HERE/f'selection-{step}.json'),weights_sha=ev.sha(w.JOB/f'{step}.pt')))
    if eligible:
        values=forecast(step,'test',device);dt,_,_,swa_test,_=parents.load_test()
        score=blend(swa_test,values,dt['off'],weight);template=pl.read_parquet(ev.TEMPLATE)
        rebuilt=template.with_columns(pl.Series('score',score[dt['template_order']]).cast(template.schema['score']))
        path=w.HERE/f'submission-f6-swa-{step}.parquet'
        with TemporaryDirectory(dir=w.HERE) as tmp:
            pending=Path(tmp)/'test.parquet';rebuilt.write_parquet(pending);got=pl.read_parquet(pending)
            if not np.isfinite(score).all() or not got.equals(rebuilt) or not got.select(ev.KEY).equals(template.select(ev.KEY)) or got.schema!=template.schema:
                raise ValueError('Submission round trip failed')
            os.replace(pending,path)
        ev.write_report(w.HERE/f'release-{step}.json',dict(sha=ev.sha(path),validation_sha=ev.sha(w.HERE/f'validation-{step}.json'),rows=len(score),feeds=len(dt['off'])-1,public=None))
    print('Full F6 validation',step,solo['summary']['ndcg'],weight,{k:v['delta'] for k,v in waves.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--step',type=int,required=True);parser.add_argument('--device',choices=['cpu','cuda'],required=True)
    args=parser.parse_args(); evaluate(args.step,args.device)
