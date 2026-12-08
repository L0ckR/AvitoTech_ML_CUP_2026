"""CPU-only checks of the actual 42/80 graph continuation and 16 fine-tune signals."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from . import adapt, evaluate as ev, train
from .collab_input import continue_graph as graph
from .collab_input import pair
from .event_counts import build as types
from .seq_covisits.full import build as sequence
from .trajectory_extras import export as trajectory

HERE=Path(__file__).resolve().parent
SEED,STEP=42,80
SOURCE_SHA='9032fff273824ef9c2b0d708f105bf8b7b86c50f40e83e0d3697c49b47afc25f'
FORECAST_SHA='1d23f94b304908926fe73da83d00106bb248b1629aafb15d9fea2712639393aa'


def digests(split):
    typ,seq,traj=hashlib.sha256(),hashlib.sha256(),hashlib.sha256()
    nrow=0
    for part in train.parts(split):
        basename=f'{split}-{part:03d}.npy'
        for hasher,path,ncol in ((typ,types.WORK/basename,10),(seq,sequence.WORK/basename,4)):
            a=np.load(path,mmap_mode='r')
            if a.dtype!=np.float32 or a.shape[1]!=ncol:
                raise ValueError(f'Native cache schema changed: {path}')
            hasher.update(memoryview(a).cast('B'))
        nrow+=len(a)
        p=trajectory.WORK/split/f'{part:03d}.parquet'
        traj.update(f'{part:03d} {ev.sha(p)}\n'.encode('ascii'))
    suffix='build.json' if split=='val' else 'build-test.json'
    refs=[json.loads(p.read_text()) for p in (types.HERE/suffix,sequence.HERE/suffix,
          Path(trajectory.__file__).with_name(f'export-{split}.json'))]
    out=[h.hexdigest() for h in (typ,seq,traj)]
    assert out==[refs[0]['feature_sha256'],refs[1]['feature_sha256'],refs[2]['aggregate_file_sha256']]
    assert nrow==refs[0]['query_rows']==refs[1]['query_rows']
    assert refs[0]['donor_shard_digest']==refs[1]['donor_shard_digest']
    return dict(counts=out[0],sequence=out[1],trajectory=out[2],rows=nrow)


def guard(gate):
    terms=('real_vs_zero','blend_real_vs_parent','blend_real_vs_blend_zero')
    waves={w:{'paired':{k:{'delta':.001} for k in terms}} for w in ('early','late')}
    curve=[.20 if dose==.125 else .19 for dose in ev.GRID]
    good=dict(shared_weight=.125,waves=waves, grid=ev.GRID,calibration_real_ndcg=curve,
              parent_sha=ev.PARENT_SHA,data_sha=ev.DATA_SHA,passes_predeclared_checks=True)
    assert gate(good)
    fails=0
    for w in waves:
        for k in terms:
            for v in (0.,-.001):
                trial=copy.deepcopy(good)
                trial['waves'][w]['paired'][k]['delta']=v
                trial['passes_predeclared_checks']=False
                assert not gate(trial)
                fails+=1
    assert not gate(dict(good,shared_weight=0.,calibration_real_ndcg=[.2]*len(curve),passes_predeclared_checks=False))
    for wrong in ({'shared_weight':0.}, {'parent_sha':'0'*64}, {'data_sha':'0'*64},
                  {'passes_predeclared_checks':False}):
        try:
            gate(dict(good,**wrong))
        except ValueError:
            continue
        raise AssertionError(f'Tampered gate accepted {wrong}')
    return fails+5


def learning(model,batch):
    selected=adapt.tune_only_top(model)
    opt=torch.optim.AdamW(selected.values(),lr=1e-4,weight_decay=0.)
    steps=[]
    for step in range(2):
        torch.manual_seed(107007+step)
        obj=adapt.loss(model,batch,'cpu')/len(batch.feed_index)
        opt.zero_grad()
        obj.backward()
        layer=model.finetune_mlp
        def grad(module):
            return float(module.weight.grad.abs().max())
        steps.append(dict(loss=float(obj.detach()),first_weight_grad=grad(layer[0]),out_weight_grad=grad(layer[2])))
        assert np.isfinite(steps[-1]['loss']) and np.isfinite(steps[-1]['out_weight_grad'])
        opt.step()
    model.eval()
    with torch.no_grad():scores=model(batch,model.dense_features(batch))[batch.candidate_mask].cpu().numpy()
    return steps,scores


def test_template():
    from .seed_pool import canonical
    keys,_=canonical('test')
    raw=[]
    for k in train.parts('test'):
        shard=train.Shard('test',k)
        raw.append(trajectory.native_keys(shard))
    if not pl.concat(raw).sort(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError('The graph adapter test features do not span the official submission template')
    receipt=json.loads((ev.kernel.HERE/'submission.json').read_text())
    if ev.sha(ev.TEMPLATE)!=receipt['template_sha256']:
        raise ValueError('Different competition sample file')
    return dict(rows=len(keys),feeds=keys['feed_id'].n_unique(),sample_sha=receipt['template_sha256'])


def main():
    from . import action_extras as task
    torch.set_num_threads(2)
    torch.manual_seed(52386)
    args=SimpleNamespace(device='cpu',bank_mode='mmap',microbatch=4,seed=SEED,step=STEP)
    source,sha=graph.load_source_graph(SEED,STEP,'cpu')
    report=json.loads((pair.HERE/'paired-results.json').read_text())
    assert sha==SOURCE_SHA==report['checkpoint_sha']==ev.sha(pair.WORK/'paired.pt')
    assert report['predictions']['real']==FORECAST_SHA
    got=task.base_prediction(SEED,STEP,args,'val',sha)
    # Both the training pointer and the real branch forecast must match the independent pair receipt.
    path,receipt=got
    assert receipt=={'source_sha':SOURCE_SHA,'forecast_sha':FORECAST_SHA}
    assert ev.sha(path)==FORECAST_SHA and path.resolve()==(pair.WORK/'real-val.parquet').resolve()
    try:
        task.base_prediction(SEED,STEP,args,'val','0'*64)
    except (ValueError, RuntimeError, AssertionError):
        pass
    else:
        raise AssertionError('Accepted a foreign source digest for the stored forecast')

    split='val';part=0
    roster,fit_sha=adapt.fit_roster()
    shard,block,lut=train.prepare(split,part,train.get_bank(split,'mmap','cpu'),'cpu')
    ids=roster[part][:6]
    assert len(ids)==6 and len(np.unique(shard.size[ids]))>=2
    canonical=graph.converter_for(shard)(block,ids,lut)
    real=task.converter_for('cpu','real')(shard)(block,ids,lut)
    zero=task.converter_for('cpu','zero')(shard)(block,ids,lut)
    mask=canonical.candidate_mask
    rows=np.concatenate([np.arange(shard.offset[f],shard.offset[f+1]) for f in ids])
    np.testing.assert_array_equal(canonical.candidate_row[mask],rows)
    for b in (real,zero):
        for key in canonical.__dataclass_fields__:
            v=getattr(canonical,key)
            if key=='finetune_extras':continue
            actual=getattr(b,key)
            if isinstance(v,torch.Tensor):torch.testing.assert_close(actual,v,atol=0,rtol=0)
            else:assert actual==v
        torch.testing.assert_close(source.dense_features(b),source.dense_features(canonical),atol=0,rtol=0)
    assert mask.logical_not().any() and real.finetune_extras.shape==(*mask.shape,16)
    assert not torch.any(zero.finetune_extras) and not torch.any(real.finetune_extras[~mask])
    native=[np.load(work/f'{split}-{part:03d}.npy',mmap_mode='r')[rows] for work in (types.WORK,sequence.WORK)]
    trajfile=trajectory.WORK/split/f'{part:03d}.parquet'
    trajectory_vals=pl.read_parquet(trajfile).select(trajectory.FIELDS).to_numpy()[rows]
    expected=np.column_stack((np.log1p(native[0]),np.log1p(native[1][:,:3]),trajectory_vals)).clip(-10,10).astype('f4')
    np.testing.assert_array_equal(real.finetune_extras[mask].numpy(),expected)
    assert len(task.FIELDS)==16 and np.count_nonzero(expected[:,:10]) and np.count_nonzero(expected[:,10:13]) and np.count_nonzero(expected[:,13:])
    realnet,zeronet=task.expanded(source).eval(),task.expanded(source).eval()
    assert realnet.config.n_finetune_extras==16
    with torch.no_grad():
        first=realnet(real,realnet.dense_features(real))[mask]
        second=zeronet(zero,zeronet.dense_features(zero))[mask]
        native_score=source(canonical,source.dense_features(canonical))[mask]
        torch.testing.assert_close(first,second,atol=0,rtol=0)
        torch.testing.assert_close(first,native_score,atol=0,rtol=0)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            archived_replay=source(canonical,source.dense_features(canonical))[mask].float().numpy()
    keys=pl.DataFrame(dict(feed_id=np.repeat(shard.feed[ids],shard.size[ids]),item_id=shard.iid[rows]))
    archived=pl.scan_parquet(path).filter(pl.col('feed_id').is_in(shard.feed[ids].tolist())).collect()
    aligned=keys.join(archived,on=['feed_id','item_id'],how='left',maintain_order='left',validate='1:1')['score']
    assert not aligned.null_count()
    similarity=float(np.corrcoef(archived_replay,aligned.to_numpy())[0,1])
    assert similarity>.995
    a,new_a=learning(realnet,real)
    b,new_b=learning(zeronet,zero)
    assert a[0]['first_weight_grad']==0 and a[0]['out_weight_grad']>0 and a[1]['first_weight_grad']>0
    assert all(s['first_weight_grad']==0 for s in b)
    difference=np.abs(new_a-new_b)
    assert np.isfinite(difference).all() and difference.max()>0
    evidence={}
    for split in ('val','test'):
        ours=digests(split)
        receipt=task.provenance(split)
        # The production receipt must bind all the auxiliary arrays.
        tokens=json.dumps(receipt)
        assert all(ours[k] in tokens for k in ('counts','sequence','trajectory'))
        evidence[split]=ours
    failed_guards=guard(task.eligible)
    out=dict(device='cpu',seed=SEED,source_step=STEP,source_sha256=sha,source_prediction_sha256=FORECAST_SHA,
             fit_sha256=fit_sha,part=part,feed_ids=shard.feed[ids].tolist(),valid_candidates=len(rows),
             padded_slots=int((~mask).sum()),dense_width=source.config.n_dense,fields=list(task.FIELDS),hashes=evidence,
             test_template=test_template(),eligible_rejection_cases=failed_guards,cpu_vs_paired_forecast_correlation=similarity,
             initial_max_score_difference=float((first-second).abs().max()),
             max_score_difference_after_updates=float(difference.max()),real_updates=a,zero_updates=b)
    ev.write_report(HERE/'action-smoke.json',out)
    print('Action smoke passed:',len(rows),float(difference.max()),flush=True)


if __name__=='__main__': main()
