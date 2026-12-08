"""Evaluate changes to the full r02 at the two-choice source and on frozen official waves."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..supervised_item_identity.evaluate import GRID,KEYS,fit_weight
from ..supervised_item_identity.crossed_context.evaluate import CROSS,save
from ..supervised_item_identity.trajectory_choice.data import WORK as TRAJECTORY
from ..supervised_item_identity.trajectory_choice.evaluate import extended
from ..target_guided_updates.consensus.evaluate import inputs
from ..target_guided_updates.evaluate import FIT_END,TUNE_END,assess,components,digest,merge,official_scorer

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-crossed-slate-r02')
SOURCE=('late-same','late-diff','late-same-near','late-diff-near')
CONTROL=('ordinary','shuffled')
ARMS=('real',*CONTROL)
CALIBRATED=(*ARMS,'real_over_ordinary','real_over_shuffled')
NATIVE=Path('/tmp/avito-cross-seed-latents-039/seed42-keys.parquet')
CHECKPOINT=Path('/tmp/avito-fulltrain/results/train-r02/seed-42/pretrained.pt')
HASH='3c5cb441049a348033f64ec60b3b4ef0218c25c17290410a43d0e96640a03473'


def read(path):
    return json.loads(path.read_text())


def training_checks():
    plan=read(HERE/'training.json')
    assert plan['model_sha256']==digest(CHECKPOINT)==HASH
    assert plan['schedule_sha256']==digest(WORK/'schedule.npz')
    models={}
    for arm in ARMS:
        rec=read(HERE/f'{arm}.json')
        assert rec['plan_sha256']==plan['plan_sha256'] and rec['roster_sha256']==plan['roster_sha256']
        assert rec['init_sha256']==HASH and rec['weights_sha256']==digest(WORK/f'{arm}.pt')
        assert rec['changed_tensors']==46 and rec['steps']==plan['steps']
        models[arm]=rec['weights_sha256']
    return dict(fit_assignments=plan['fit'],steps=plan['steps'],schedule_sha256=plan['schedule_sha256'],
                roster_sha256=plan['roster_sha256'],checkpoint_sha256=HASH,trained_models_sha256=models)


def correct(x):
    return (np.sign(x)+1)*.5


def changes(x,ref):
    move=correct(x)-correct(ref)
    return dict(incorrect_to_correct=int(((x>0)&(ref<0)).sum()),correct_to_incorrect=int(((x<0)&(ref>0)).sum()),
                ties_changed=int(((np.sign(x)!=np.sign(ref))&((x==0)|(ref==0))).sum()),net_accuracy=float(move.mean()))


def oracle_for_orders(scores,arms):
    values=np.stack([scores[k]['ndcg'] for k in arms])
    delta=values-values[0]
    best=delta.max(axis=0)
    selected=delta[1]
    return dict(candidate_orders=list(arms),feeds=selected.size,base_ndcg=float(values[0].mean()),
                positive_real_delta_all_feed_mean=float(np.maximum(selected,0).mean()),
                negative_real_delta_all_feed_mean=float(np.minimum(selected,0).mean()),
                real_feeds_strictly_improved=int((selected>1e-12).sum()),
                best_arm_per_feed_delta=float(best.mean()),best_arm_per_feed_ndcg=float(values.max(axis=0).mean()),
                any_arm_strictly_improves_feeds=int((best>1e-12).sum()))


def parity():
    import torch
    from experiments.target_039.position_permutation.refit import train as canonical
    canonical.set_libraries('cpu')
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    model=canonical.model_from(ck,'cpu').eval()
    data,_=canonical.prepare_validation(ck)
    data.set_normalization(ck['normalization'])
    source=pl.read_parquet(NATIVE,columns=[*KEYS,'raw']).sort(KEYS)
    fresh=pl.read_parquet(WORK/'base-val.parquet').sort(KEYS)
    ix=data.keys.select(KEYS).cast(source.select(KEYS).schema)
    allscores=ix.select(KEYS).join(source,on=KEYS,how='left',validate='1:1',maintain_order='left').join(fresh,on=KEYS,how='left',validate='1:1',maintain_order='left')
    assert allscores.null_count().to_numpy().sum()==0
    ref=allscores['raw'].to_numpy();gpu=allscores['base'].to_numpy()
    n=np.diff(data.offsets);h=np.diff(data.history_offsets)
    order=np.lexsort((n,h//32,n//32))
    errors=[];rows_checked=0
    with torch.inference_mode():
        for batch in np.linspace(0,(len(order)-1)//32,16,dtype=int):
            ids=order[batch*32:(batch+1)*32]
            b=canonical.device_batch([data[int(k)] for k in ids],'cpu')
            b={k:v for k,v in b.items() if k not in ('position','pos','target')}
            s=model(b)[~b['candidate_padding']].numpy()
            idx=np.concatenate([np.arange(data.offsets[g],data.offsets[g+1]) for g in ids])
            errors.append([float(abs(s-ref[idx]).max()),float(abs(s-gpu[idx]).max())])
            rows_checked+=len(s)
    mx=np.max(errors,axis=0)
    assert mx[0]<3e-5, mx
    ff=fresh['feed_id'].to_numpy();ii=fresh['item_id'].to_numpy();yy=pl.read_parquet(NATIVE,columns=[*KEYS,'target']).sort(KEYS)['target'].to_numpy()
    assert source.select(KEYS).equals(fresh.select(KEYS))
    a=assess(source['raw'].to_numpy(),ff,ii,yy);b=assess(fresh['base'].to_numpy(),ff,ii,yy)
    dr=source['raw'].to_numpy().astype(float)-fresh['base'].to_numpy().astype(float)
    result=dict(rows_checked_cpu=rows_checked,cpu_to_historical_max=float(mx[0]),cpu_to_gpu_max=float(mx[1]),
                all_rows=len(ff),gpu_to_historical_max=float(abs(dr).max()),gpu_to_historical_rms=float(np.sqrt(np.mean(dr**2))),
                positive_rank_differences=int(((yy>0)&(a['rank']!=b['rank'])).sum()),
                target_changes=extended(b,a,yy,ff),native_base_file_sha256=digest(WORK/'base-val.parquet'),
                historical_file_sha256=digest(NATIVE))
    save(HERE/'native-parity.json',result)
    return result


def source():
    assert digest(CHECKPOINT)==HASH
    result=dict(underlying_pretraining_saw_production_records=True,training=training_checks(),checkpoint_sha256=HASH,sets={})
    source_bias=read(CHECKPOINT.parent/'run.json')['pretraining']
    for name in SOURCE:
        exports=WORK/f'source-{name}.npz'
        folder=TRAJECTORY/name
        with np.load(exports) as z:
            roster=z['roster']; np.testing.assert_array_equal(roster,np.load(folder/'roster.npy',mmap_mode='r'))
            planes={k:z[k].astype('f8') for k in ('base',*ARMS)}
            source_positions=z['positions'].reshape(-1,4)
        feed=np.load(folder/'feed.npy',mmap_mode='r').reshape(-1,4)
        iid=np.load(folder/'item.npy',mmap_mode='r').reshape(-1,4)
        np.testing.assert_array_equal(feed,roster[:,[2,2,3,3]])
        np.testing.assert_array_equal(iid,roster[:,[0,1,1,0]])
        pos=np.load(folder/'pos.npy',mmap_mode='r').reshape(-1,4).astype('i4')
        np.testing.assert_array_equal(pos,source_positions)
        assert all(v.shape==pos.shape and np.isfinite(v).all() for v in planes.values())
        # The source-only display nuisance is diagnostic and never enters an official prediction.
        planes['prior_display_bias']=np.take(source_bias['position_bias'],np.searchsorted(source_bias['position_upper_bounds'],pos))
        a=pos[:,0]-pos[:,1]; b=pos[:,3]-pos[:,2]
        assert (a!=0).all() and (b!=0).all()
        equal=((a>0)==(b>0));near=(abs(a)<=10)&(abs(b)<=10)
        indiv={k:np.column_stack((s[:,0]-s[:,1],s[:,2]-s[:,3])) for k,s in planes.items()}
        units={k:s.sum(1) for k,s in indiv.items()}
        noise={k:float(np.sqrt(np.mean((s-planes['base'])**2))) for k,s in planes.items()}
        subsets={}
        for scope,select in [('all',np.ones(len(a),bool)),('near',near),('same_order',equal),('reverse_order',~equal),
                             ('near_same_order',near&equal),('near_reverse_order',near&~equal)]:
            if not select.any():
                subsets[scope]=dict(quadruples=0)
                continue
            n=int(select.sum())
            diff={k:v[select] for k,v in units.items()}
            score={}
            for k,margin in diff.items():
                individual=indiv[k][select]
                score[k]=dict(assignment_accuracy=float(correct(margin).mean()),assignment_correct=int((margin>0).sum()),
                     assignment_wrong=int((margin<0).sum()),assignment_ties=int((margin==0).sum()),
                     assignment_logloss=float(np.logaddexp(0.,-margin).mean()),per_display_accuracy=float(correct(individual).mean()),
                     both_displays_correct=int(np.all(individual>0,axis=1).sum()),neither_display_correct=int(np.all(individual<0,axis=1).sum()))
            comparisons={k+'_minus_base':changes(v,diff['base']) for k,v in diff.items() if k!='base'}
            comparisons.update({'real_minus_'+k:changes(diff['real'],diff[k]) for k in CONTROL})
            subsets[scope]=dict(quadruples=n,positive_higher_in_both=int(((pos[:,0]<pos[:,1])&(pos[:,2]<pos[:,3])&select).sum()),
                                positive_lower_in_both=int(((pos[:,0]>pos[:,1])&(pos[:,2]>pos[:,3])&select).sum()),metrics=score,changes=comparisons)
        result['sets'][name]=dict(roster_sha256=digest(folder/'roster.npy'),scores_sha256=digest(exports),
                  raw_change_rms=noise,subsets=subsets)
    save(HERE/'held-results.json',result)
    return result


def target():
    path=WORK/'values-val.parquet'
    d,meta=inputs()
    b,f,i,y,t,cal=[d[k] for k in ('b','f','i','y','t','prior')]
    key=pl.DataFrame({'feed_id':f,'item_id':i})
    z=pl.read_parquet(path,columns=[*KEYS,'base',*ARMS]).sort(KEYS)
    assert z.select(KEYS).cast(key.schema).equals(key) and not key.is_duplicated().any()
    assert not z.null_count().to_numpy().any()
    raw={k:z[k].to_numpy().astype(float) for k in ('base',*ARMS)}
    assert all(np.isfinite(u).all() for u in raw.values())
    orig=pl.read_parquet(NATIVE,columns=[*KEYS,'raw','target']).sort(KEYS)
    assert orig.select(KEYS).cast(key.schema).equals(key) and np.array_equal(y,orig['target'])
    assert digest(CHECKPOINT)==HASH and read(NATIVE.parent/'seed42-manifest.json')['keys_sha256']==digest(NATIVE)
    orig=orig['raw'].to_numpy().astype(float)
    native_diff=raw['base']-orig
    raw_audit=dict(rows=len(orig),max_abs=float(abs(native_diff).max()),rms=float(np.sqrt(np.mean(native_diff**2))),
                   correlation=float(np.corrcoef(raw['base'],orig)[0,1]),number_over_1e_4=int((np.abs(native_diff)>.0001).sum()),
                   native_checkpoint_sha256=HASH,prior_cache_sha256=digest(NATIVE))
    cpu_reference=read(HERE/'native-parity.json')
    assert cpu_reference['native_base_file_sha256']==digest(WORK/'base-val.parquet') and cpu_reference['historical_file_sha256']==digest(NATIVE)
    base_export=pl.read_parquet(WORK/'base-val.parquet').sort(KEYS)
    assert base_export.select(KEYS).cast(key.schema).equals(key)
    np.testing.assert_array_equal(raw['base'],base_export['base'])
    assert cpu_reference['cpu_to_historical_max']<3e-5
    raw_audit['native_backend_replay']=cpu_reference
    st,n=components(f)
    signals={}
    for k in ARMS:
        v=raw[k]-raw['base']
        signals[k]=v-np.repeat(np.add.reduceat(v,st)/n,n)
    protected_rms={k:float(np.sqrt((np.add.reduceat(sig**2,st)/n)[cal[st]].mean())) for k,sig in signals.items()}
    rms=protected_rms['real']
    for k in ARMS:signals[k]/=max(rms,1e-8)
    for k in CONTROL:signals['real_over_'+k]=signals['real']-signals[k]
    models={'public_base':b};coeff={}
    for k,v in signals.items():models[k],coeff[k]=fit_weight(b,v,d)
    for k in CONTROL:models[k+'_fixed_real']=merge(b,signals[k],coeff['real']['weight'])
    for k in ARMS:models[k+'_diagnostic_eighth']=merge(b,signals[k],.125)
    judge=official_scorer()
    result=dict(source_sha256=digest(path),protocol_sha256=digest(HERE/'official-protocol.md'),training=training_checks(),raw_audit=raw_audit,
                calibration=dict(grid=GRID,shared_real_rms=rms,each_arm_native_rms=protected_rms,
                                 feeds=int(cal[st].sum()),weights=coeff),waves={})
    with np.load(CROSS) as archive:
        assert archive['prior_hash'].item()==meta['prior_sha256']
        older=archive['train_mask'];oo=archive['baseline'][older]
    for wave,m in [('older_5006',older),('calibration',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=[u[m] for u in (f,i,y)]
        if wave=='older_5006':
            vv={'public_base':oo,**{k:merge(oo,signals[k][m],w['weight']) for k,w in coeff.items()}}
            for k in CONTROL:vv[k+'_fixed_real']=merge(oo,signals[k][m],coeff['real']['weight'])
            for k in ARMS:vv[k+'_diagnostic_eighth']=merge(oo,signals[k][m],.125)
        else:vv={k:v[m] for k,v in models.items()}
        scores={k:assess(v,ff,ii,yy,judge) for k,v in vv.items()}
        for k in ('base',*ARMS):scores['raw_'+k]=assess(raw[k][m].astype('f4'),ff,ii,yy,judge)
        controls=[(k,'public_base') for k in vv if k!='public_base']+[
                  ('real',k) for ctrl in CONTROL for k in (ctrl,ctrl+'_fixed_real')]+[
                  ('raw_'+k,'raw_base') for k in ARMS]+[('raw_real','raw_'+k) for k in CONTROL]+[
                  ('real_diagnostic_eighth',k+'_diagnostic_eighth') for k in CONTROL]
        result['waves'][wave]=dict(feeds=len(scores['public_base']['ndcg']),ndcg={k:v['summary']['ndcg'] for k,v in scores.items()},
                   comparisons={a+'_minus_'+b:extended(scores[a],scores[b],yy,ff) for a,b in controls})
        if wave in ('early','late'):
            target_ndcg={'early':.3836177174603258,'late':.3829634213681394}[wave]
            np.testing.assert_allclose(result['waves'][wave]['ndcg']['public_base'],target_ndcg,rtol=0,atol=1e-12)
            result['waves'][wave]['oracle_at_real_weight']=oracle_for_orders(
                scores,('public_base','real',*(k+'_fixed_real' for k in CONTROL)))
            result['waves'][wave]['oracle_at_diagnostic_eighth']=oracle_for_orders(
                scores,('public_base',*(k+'_diagnostic_eighth' for k in ARMS)))
    result['primary_pass_both']=all(result['waves'][v]['comparisons']['real_minus_public_base']['delta']>0 for v in ('early','late'))
    save(HERE/'official-results.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['source','val','parity','all'])
    args=p.parse_args()
    if args.step in ('parity','all'):parity()
    if args.step in ('source','all'):source()
    if args.step in ('val','all'):target()
