"""Use only matched assignments for earlier revealed channels, in the native r02 inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
import torch

from .train import HERE, WORK, prepare, batches, native
from ...production_budget_audit.evaluation.score import inputs, assess, compare, map_to_archive, official_scorer
from ...catalog_comparisons.missing_history_context.direct.evaluate import fit_readout
from ...sequential_transducer.context_readout.fit import make_baseline

ROOT = Path('/tmp/avito-input-information-transfer')
MODES = ['real_both','sham_both','real_mixed','sham_mixed','real_structural','sham_structural']


@torch.inference_mode()
def forward(split, device):
    native.set_libraries(device)
    data, keys, order, archive, fold, models, norms = prepare(device,split)
    bank = ROOT/('forward-'+split)
    audit=json.loads((bank/'ready.json').read_text())
    source={k:np.load(bank/(k+'.npy'),mmap_mode='r') for k in ('feed','length','source','type','real','sham','real_pos','sham_pos')}
    feed=data.feeds['feed_id'].to_numpy()
    mapping=np.searchsorted(source['feed'],feed)
    np.testing.assert_array_equal(source['feed'][mapping],feed)
    lens=np.diff(data.history_offsets)
    np.testing.assert_array_equal(source['length'][mapping],lens)
    sl=source['source'][mapping]
    et=source['type'][mapping]
    index=np.arange(sl.shape[1])[None,:]
    valid=index<lens[:,None]
    np.testing.assert_array_equal(sl[valid],data.history_codes['source'].numpy())
    np.testing.assert_array_equal(et[valid],data.history_codes['type'].numpy())
    good=(source['real_pos'][mapping]>=0)&(source['sham_pos'][mapping]>=0)&(sl==0)&valid
    real=source['real'][mapping]
    sham=source['sham'][mapping]
    assert np.all(real[good]>0) and np.all(sham[good]>0)
    for k in ('real','sham'):
        other=source[k+'_pos'][mapping]
        assert np.all(other[good]>np.broadcast_to(index,sl.shape)[good])
        np.testing.assert_array_equal(np.take_along_axis(sl,other.clip(min=0),axis=1)[good],source[k][mapping][good])
    state=torch.load(WORK/'tokens.pt',map_location='cpu',weights_only=True)
    mixed=state['mixed'].numpy()[et]
    variants={}
    for name in MODES:
        mask=good.copy()
        if name.endswith('mixed'):mask &= mixed
        if name.endswith('structural'):mask &= ~mixed
        variants[name]=np.where(mask,real if name.startswith('real') else sham,sl)
    dest=WORK/('previous-'+split)
    dest.mkdir(exist_ok=True,parents=True)
    keys.write_parquet(dest/'keys.parquet')
    fs=np.diff(data.offsets)
    scores={k:np.empty(len(keys),'f4') for k in ['native',*MODES]}
    for g,pick in batches(np.arange(len(data)),fold,fs,lens,None):
        model=models[g]
        data.set_normalization(norms[g])
        batch=native.device_batch([data[int(h)] for h in pick],device)
        batch.pop('target',None)
        rows=np.concatenate([np.arange(data.offsets[q],data.offsets[q+1]) for q in pick])
        valid_c=~batch['candidate_padding']
        scores['native'][rows]=model(batch)[valid_c].cpu().numpy()
        hl=batch['history_source'].shape[1]
        for k,v in variants.items():
            b={**batch,'history_source':torch.tensor(v[pick,:hl],device=device,dtype=torch.long)}
            scores[k][rows]=model(b)[valid_c].cpu().numpy()
    for k,v in scores.items():
        assert np.isfinite(v).all()
        np.save(dest/(k+'.npy'),v[order])
    rmse=float(np.mean((scores['native'][order]-archive['score'].to_numpy())**2)**.5)
    assert rmse<1e-5
    note=dict(rows=len(keys),rmse=rmse,matched_zero=int(good.sum()),mixed=int((good&mixed).sum()),feeds=int(good.any(1).sum()))
    (HERE/('previous-'+split+'-forward.json')).write_text(json.dumps(note,indent=2)+'\n')


def evaluate():
    f,i,y,b,archive,waves=inputs()
    _,_,fit,_=make_baseline()
    src=WORK/'previous-val'
    key=pl.read_parquet(src/'keys.parquet')
    np.testing.assert_array_equal(key['feed_id'],f)
    np.testing.assert_array_equal(key['item_id'],i)
    zero=np.load(src/'native.npy').astype('f8')
    dx={k:np.load(src/(k+'.npy')).astype('f8')-zero for k in MODES}
    wrap=lambda *c: np.column_stack(c)
    real=wrap(*[dx['real_'+k]-dx['sham_'+k] for k in ('mixed','structural')])
    control=wrap(*[dx['sham_'+k] for k in ('mixed','structural')])
    pred,coeff={},{}
    grid=[0,.25,.5,1.]
    for k,X in [('specific',real),('control',control)]:
        pred[k],coeff[k]=fit_readout(X,b.astype('f8'),y,f,fit)
    def score(x,w,m):
        return (b[m].astype('f8')+w*x[m]).astype('f4')
    m=waves['cal']
    cal={k:[float(assess(score(x,w,m),f[m],i[m],y[m])['ndcg'].mean()) for w in grid] for k,x in pred.items()}
    dose={k:grid[np.argmax(v)] for k,v in cal.items()}
    (HERE/'previous-calibration.json').write_text(json.dumps(dict(grid=grid,coeff=coeff,cal=cal,dose=dose),indent=2)+'\n')
    judge=official_scorer()
    out={}
    for phase,m in waves.items():
        ff,ii,yy=f[m],i[m],y[m]
        check=lambda v:assess(v,ff,ii,yy,judge)
        base=check(b[m])
        res={k:check(score(x,dose[k],m)) for k,x in pred.items()}
        res['equal_control']=check(score(pred['control'],dose['specific'],m))
        for k,x in {**dx, 'real_minus_sham':dx['real_both']-dx['sham_both']}.items():
            ar=archive[m]
            mapped=map_to_archive((ar.astype('f8')+x[m]).astype('f4'),ar,ff,ii)
            res[k]=check((b[m].astype('f8')+(mapped.astype('f8')-ar)/3).astype('f4'))
        out[phase]=dict(feeds=len(base['ndcg']),base=float(base['ndcg'].mean()),to_base={k:compare(v,base,yy) for k,v in res.items()},
           specific_to_control=compare(res['specific'],res['equal_control'],yy),
           both_real_to_sham=compare(res['real_both'],res['sham_both'],yy))
    (HERE/'previous-results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(dose,{p:round(v['to_base']['specific']['delta'],6) for p,v in out.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['val','test','evaluate'])
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    evaluate() if args.command=='evaluate' else forward(args.command,args.device)
