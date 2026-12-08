"""Shrink buyer-dependent parameter updates using only pretrained and early-fold checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
import torch

from .....position_permutation.refit import train as native
from ....production_budget_audit.forward.replay import OOF, R02
from ....production_budget_audit.evaluation.score import inputs, assess, compare, map_to_archive, official_scorer

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-bag-stability')
ARMS=('current','bag_mean','full_stable','full_size','full_sham','bag_stable')
SEEDS=(42,666,2026)


def directions(start, full, replicates, rng):
    sd={k:{} for k in ARMS}
    params={}
    for name,t in start.items():
        x=t.numpy().astype('f8').ravel()
        u=full[name].numpy().astype('f8').ravel()-x
        v=np.stack([p[name].numpy().astype('f8').ravel()-x for p in replicates])
        mean=v.mean(0)
        var=v.var(0,ddof=1)
        positions=np.arange(0,len(x),32)
        energy=np.add.reduceat(mean**2,positions)
        noise=(4./3.)*np.add.reduceat(var,positions)
        count=np.diff(np.r_[positions,len(x)])
        rel=np.clip(1-np.divide(noise,energy,out=np.ones_like(noise),where=energy>0),0,1)
        g=np.repeat(rel,count)
        keep=u*g
        norm=np.linalg.norm(keep)
        def rescale(value):
            d=np.linalg.norm(value)
            return value*(norm/d) if d>0 else keep.copy()
        common=rescale(u)
        wrong=rescale(u*np.repeat(rng.permutation(rel),count))
        assert abs(np.linalg.norm(common)-norm)<1e-8 and abs(np.linalg.norm(wrong)-norm)<1e-8
        dct={'current':u,'bag_mean':mean,'full_stable':keep,'full_size':common,'full_sham':wrong,'bag_stable':mean*g}
        for k,dx in dct.items():
            sd[k][name]=torch.tensor((x+dx).reshape(t.shape),dtype=t.dtype)
        params[name]=dict(elements=len(x),blocks=len(count),zero=int((rel==0).sum()),
             mean_gain=float(g.mean()),norm=float(np.linalg.norm(u)),retained_norm=norm,
             bag_agreement=float(1-noise.sum()/energy.sum()) if energy.sum()>0 else None)
        assert torch.equal(sd['current'][name],full[name])
    return sd,params


def package(seed):
    load=lambda p:torch.load(p,weights_only=True,map_location='cpu')
    base=native.TEACHER/f'seed-{seed}'
    st=load(base/'pretrained.pt')
    final=load(base/'model.pt')
    frames=[load(OOF/f'oof-nn-seed-{seed}-fold-{g}.pt') for g in range(3)]
    for frame in [st,*frames]:
        assert frame['model_params']==final['model_params'] and frame['feature_names']==final['feature_names']
        assert frame['normalization']==final['normalization']
    raw,details=directions(st['state_dict'],final['state_dict'],[v['state_dict'] for v in frames],np.random.default_rng(1911+seed))
    return final,raw,details


@torch.inference_mode()
def forward(device, seeds):
    WORK.mkdir(exist_ok=True,parents=True)
    native.set_libraries(device)
    all_notes={}
    data,held=native.prepare_validation(native.load_state(666))
    size=np.diff(data.offsets)
    nh=np.diff(data.history_offsets)
    raw_rows=np.concatenate([np.arange(data.offsets[g],data.offsets[g+1]) for g in held])
    keys=data.keys[raw_rows].with_row_index('unsorted').sort('feed_id','item_id')
    ix=raw_rows[keys['unsorted'].to_numpy()]
    keys.select('feed_id','item_id').write_parquet(WORK/'keys.parquet')
    roster=held[np.lexsort((nh[held],size[held]//32,nh[held]//32))]
    for seed in seeds:
        final,raw,details=package(seed)
        data.set_normalization(final['normalization'])
        model=native.model_from(final,device).eval()
        ref=pl.read_parquet(R02/f'seed-{seed}/validation_predictions.parquet').sort('feed_id','item_id')
        assert ref.select('feed_id','item_id').cast(keys.select('feed_id','item_id').schema).equals(keys.select('feed_id','item_id'))
        for name in ARMS:
            model.load_state_dict(raw[name])
            values=np.full(len(data.keys),np.nan,'f4')
            for a in range(0,len(roster),32):
                pick=roster[a:a+32]
                rows=np.concatenate([np.arange(data.offsets[g],data.offsets[g+1]) for g in pick])
                batch=native.device_batch([data[int(g)] for g in pick],device)
                batch.pop('target',None)
                values[rows]=model(batch)[~batch['candidate_padding']].cpu().numpy()
            v=values[ix]
            assert np.isfinite(v).all()
            if name=='current':
                rmse=float(np.mean((v-ref['score'].to_numpy())**2)**.5)
                assert rmse<1e-5, (seed, device, rmse)
            np.save(WORK/f'{seed}-{name}.npy',v)
        all_notes[seed]=dict(rmse=rmse,params=details)
        (HERE/f'parameters-{seed}.json').write_text(json.dumps(dict(device=device, **all_notes[seed]),indent=2)+'\n')
        print(seed,rmse,flush=True)


def evaluate():
    f,i,y,b,_,m=inputs()
    held=m['early']|m['late']
    keys=pl.read_parquet(WORK/'keys.parquet')
    f,i,y,b=f[held],i[held],y[held],b[held]
    np.testing.assert_array_equal(keys['feed_id'],f)
    np.testing.assert_array_equal(keys['item_id'],i)
    added={a:np.zeros_like(b,dtype='f8') for a in ARMS}
    for s in SEEDS:
        ref=pl.read_parquet(R02/f'seed-{s}/validation_predictions.parquet').sort('feed_id','item_id')['score'].to_numpy()
        pred0=np.load(WORK/f'{s}-current.npy').astype('f8')
        for name in ARMS:
            dx=np.load(WORK/f'{s}-{name}.npy').astype('f8')-pred0
            mapped=map_to_archive((ref.astype('f8')+dx).astype('f4'),ref,f,i)
            added[name]+=(mapped.astype('f8')-ref)/3
    assert not added['current'].any()
    judge=official_scorer()
    report={}
    for phase,sel in [('early',m['early'][held]),('late',m['late'][held])]:
        yy=y[sel]
        vals={k:assess((b[sel].astype('f8')+v[sel]).astype('f4'),f[sel],i[sel],yy,judge) for k,v in added.items()}
        report[phase]=dict(base=float(vals['current']['ndcg'].mean()),vs_base={k:compare(v,vals['current'],yy) for k,v in vals.items()},
            primary_to_controls={k:compare(vals['full_stable'],vals[k],yy) for k in ('full_size','full_sham','bag_mean')},
            bag_stable_to_bag=compare(vals['bag_stable'],vals['bag_mean'],yy))
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print({p:{k:round(x['delta'],6) for k,x in v['vs_base'].items()} for p,v in report.items()})


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['forward','evaluate'])
    a.add_argument('--device',default='cuda')
    a.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    args=a.parse_args()
    forward(args.device,args.seeds) if args.action=='forward' else evaluate()
