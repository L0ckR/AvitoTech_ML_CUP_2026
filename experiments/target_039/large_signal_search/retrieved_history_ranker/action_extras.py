"""Adapt graph checkpoints to validation with a paired 16-input MLP; graph inputs remain real in both arms."""
import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import adapt, domain_extras as domain, evaluate as ev, inputs, train
from .collab_input import continue_graph as graph, pair
from .collab_input.evaluate_pair import measure
from .event_counts import build as counts
from .population import features
from .seq_covisits.full import build as seq
from .trajectory_extras import export as trajectory
from avito_ranker.model.checkpoint import Checkpoint, build_ranker

FIELDS=(*counts.NAMES,*seq.FIELDS[:3],*trajectory.FIELDS)
GRAPH_FIELDS=features.NAMES
SHARED_SOURCES=('graph_index','graph_kernel','donor_sha','typed_source_sha','count_catalog_sha',
                'count_kernel','sequence_kernel','trajectory_model','trajectory_book')


def expanded(source):
    expected=(*inputs.NAMES,*GRAPH_FIELDS)
    if tuple(column.file for column in source.config.view.columns)!=expected or source.config.n_finetune_extras:
        raise ValueError('Expected a genuine graph-trained checkpoint without an existing validation MLP')
    torch.manual_seed(adapt.SEED)
    ck=Checkpoint(source.config,source.state_dict(),inference_domain=source.inference_domain)
    model=build_ranker(ck,n_finetune_extras=len(FIELDS))
    model.use_validation_domain()
    return model


def matrix(shard):
    sp=shard.split; part=int(shard.part); size=len(shard.iid)
    raw_counts=np.load(counts.WORK/f'{sp}-{part:03d}.npy',mmap_mode='r',allow_pickle=False)
    sequence=np.load(seq.WORK/f'{sp}-{part:03d}.npy',mmap_mode='r',allow_pickle=False)
    if (raw_counts.shape!=(size,len(counts.NAMES)) or raw_counts.dtype!=np.float32 or
        sequence.shape!=(size,len(seq.FIELDS)) or sequence.dtype!=np.float32):
        raise ValueError('Action counts or co-visits have unexpected candidate dimensions')
    if np.any(raw_counts<0) or np.any(sequence<0) or not np.isfinite(raw_counts).all() or not np.isfinite(sequence).all():
        raise ValueError('Invalid action or sequence features')
    # The encoder's three exports are already similarity, normalized score, and presence.
    return np.column_stack((np.log1p(raw_counts),np.log1p(sequence[:,:3]),trajectory.read_matrix(shard)))


def converter_for(device,arm):
    if arm not in ('real','zero'):raise ValueError('Unknown action MLP arm')
    def prepare(shard):
        convert_graph=graph.converter_for(shard)
        values=torch.tensor(matrix(shard),device=device) if arm=='real' else None
        def convert(block,ids,lut):
            if block.shard is not shard and getattr(block.shard,'source',None) is not shard:
                raise ValueError('Action columns belong to a different input shard')
            batch=convert_graph(block,ids,lut)
            if batch.inputs.shape[-1]!=len(inputs.NAMES)+len(GRAPH_FIELDS):
                raise ValueError('A graph-trained model requires all ten graph inputs')
            if values is None:
                extras=batch.inputs.new_zeros((*batch.candidate_mask.shape,len(FIELDS)))
            else:
                extras=values[batch.candidate_row].clamp(-10,10)
                extras.masked_fill_(~batch.candidate_mask[...,None],0)
            return replace(batch,finetune_extras=extras)
        return convert
    return prepare


def provenance(split):
    expected={'val':(14423,1389971),'test':(28595,2904806)}[split]
    note=domain.full_receipt(split)
    suffix='' if split=='val' else '-test'
    sc=json.loads((seq.HERE/f'build{suffix}.json').read_text())
    tc=json.loads((counts.HERE/f'build{suffix}.json').read_text())
    checked=json.loads((counts.HERE/'verified.json').read_text())
    sequence_checked=json.loads((seq.HERE/f'verified{suffix}.json').read_text())
    trajectory_checked=json.loads(Path(trajectory.__file__).with_name(f'export-{split}.json').read_text())
    if (tc['query_split']!=split or tc['donor_parts']!=512 or (tc['query_feeds'],tc['query_rows'])!=expected
        or tuple(tc['fields'])!=counts.NAMES or tc['donor_shard_digest']!=sc['donor_shard_digest']
        or tc['latest_donor_time']!=sc['latest_donor_time'] or tc['earliest_query_time']!=sc['earliest_query_time']
        or tc['query_order_sha256']!=sequence_checked['raw_keys']['native_feed_item_order_sha256']
        or checked['feature_sha256'][split]!=tc['feature_sha256'] or sequence_checked['feature_sha256']!=note['query_sha']
        or trajectory_checked['train_book_sha256']!=trajectory.BOOK_SHA or tuple(trajectory_checked['fields'])!=trajectory.FIELDS):
        raise ValueError('Typed features, candidates, trajectory or time boundaries changed')
    gcard=json.loads((features.HERE/'receipt.json').read_text())
    if tuple(gcard['fields'])!=GRAPH_FIELDS or ev.sha(features.HERE/'lookup.cpp')!=gcard['lookup_cpp_sha256']:
        raise ValueError('Different source graph fields or scoring code')
    part_digest=hashlib.sha256(); value_digest=hashlib.sha256()
    for k in train.parts(split):
        gpath=features.stage_one(split,int(k))
        g=np.load(gpath,mmap_mode='r',allow_pickle=False)
        d=np.load(counts.WORK/f'{split}-{int(k):03d}.npy',mmap_mode='r',allow_pickle=False)
        if g.shape!=(len(d),len(GRAPH_FIELDS)) or g.dtype!=np.float16 or d.dtype!=np.float32 or d.shape[1]!=len(counts.NAMES):
            raise ValueError('Feature layout differs from the official input')
        part_digest.update(f'{int(k):03d} {ev.sha(gpath)}\n'.encode('ascii'));value_digest.update(d.tobytes())
    if value_digest.hexdigest()!=tc['feature_sha256']:raise ValueError('Typed matrices differ from the raw replay')
    gs=part_digest.hexdigest()
    if split=='val' and gs!=gcard['primary']['val']['sha256_of_ordered_per_shard_hashes']:
        raise ValueError('The source graph differs from the validated dataset')
    source_graph=hashlib.sha256(json.dumps(gcard['source'],sort_keys=True).encode()).hexdigest()
    return dict(**note,graph_index=source_graph,graph_kernel=gcard['lookup_cpp_sha256'],graph_query_sha=gs,
                typed_source_sha=tc['typed_source_digest'],count_catalog_sha=tc['catalog_sha256'],
                count_kernel=tc['native_sha256'],sequence_kernel=sc['native_sha256'],count_query_sha=tc['feature_sha256'],
                native_keys_sha=tc['query_order_sha256'],query_feeds=expected[0],query_rows=expected[1])


def base_prediction(seed,step,args,split,source_sha):
    if (seed,step,split)==(42,80,'val'):
        path=pair.WORK/'real-val.parquet'
        report=json.loads((pair.HERE/'paired-results.json').read_text())
        signature=ev.sha(path)
        if report['checkpoint_sha']!=source_sha or source_sha!=graph.PAIRED_SHA or report['predictions']['real']!=signature:
            raise ValueError('Graph 42/80 paired source forecast differs from its recorded checkpoint')
        return path,dict(source_sha=source_sha,forecast_sha=signature)
    graph.job_for(seed).mkdir(parents=True,exist_ok=True)
    path,proof=graph.predictions(seed,step,args,split,'source')
    if proof!={'source_sha':source_sha,'forecast_sha':ev.sha(path)}:
        raise ValueError('Graph source prediction has a different origin')
    return path,proof


def verify_validation_source(seed,step,source_sha,forecast_sha):
    if (seed,step)==(42,80):
        path,record=base_prediction(seed,step,None,'val',source_sha)
    else:
        path=train.PRED/f'{graph.tag(seed)}-{step}-val.parquet'
        record=json.loads((graph.job_for(seed)/f'{step}-val-source.json').read_text())
    if record!={'source_sha':source_sha,'forecast_sha':forecast_sha} or ev.sha(path)!=forecast_sha:
        raise ValueError('The stored validation forecast is no longer the paired graph source')


def eligible(report):
    checks=('real_vs_zero','blend_real_vs_parent','blend_real_vs_blend_zero')
    calibration=np.asarray(report['calibration_real_ndcg'])
    if tuple(report['grid'])!=tuple(ev.GRID) or len(calibration)!=len(ev.GRID) or not np.isfinite(calibration).all():
        raise ValueError('Invalid weight search in the paired validation report')
    weight=ev.GRID[int(np.argmax(calibration))]
    if weight!=report['shared_weight'] or report['parent_sha']!=ev.PARENT_SHA or report['data_sha']!=ev.DATA_SHA:
        raise ValueError('Frozen parent, validation set or chosen dose differs')
    passed=weight>0 and all(report['waves'][w]['paired'][name]['delta']>0 for w in ('early','late') for name in checks)
    if bool(passed)!=report['passes_predeclared_checks']:raise ValueError('Validation gate fields disagree')
    return bool(passed)


def name_for(seed):
    return graph.tag(seed)+'-domain-action16'


def paths_for(seed,step,split,arm):
    tag=f'{name_for(seed)}-{arm}'
    return tag,train.PRED/f'{tag}-{step}-{split}.parquet',train.PRED/f'{tag}-half-{step}-{split}.parquet'


def run(args):
    seed,step=args.graph_seed,args.step
    if step not in graph.CHECKPOINTS or seed not in (42,666):
        raise ValueError('Unknown graph seed or milestone')
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    if args.cuda_memory_gib is not None:
        if args.device!='cuda' or args.cuda_memory_gib<=0:raise ValueError('A positive GPU cap requires CUDA')
        size=torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,args.cuda_memory_gib*2**30/size))
    work=train.WORK/name_for(seed)
    work.mkdir(exist_ok=True,parents=True)
    with (work/f'{step}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_locked(seed,step,args,work)


def run_locked(seed,step,args,work):
    source,source_sha=graph.load_source_graph(seed,step,'cpu')
    roster,roster_sha=adapt.fit_roster()
    split=args.split
    report_path=ev.HERE/f'{name_for(seed)}-{step}-pair.json'
    previous=None
    if split=='test':
        previous=json.loads(report_path.read_text())
        if not eligible(previous) or (previous['graph_seed'],previous['step'],previous['source_sha'],previous['fit_sha'])!=(seed,step,source_sha,roster_sha):
            raise ValueError('The selected paired validation run did not qualify for this source or fit roster')
        verify_validation_source(seed,step,source_sha,previous['source_prediction_sha'])
        for arm in ('real','zero'):
            _,raw,half=paths_for(seed,step,'val',arm)
            if previous['predictions'][arm]!=ev.sha(half) or previous['raw_predictions'][arm]!=ev.sha(raw):
                raise ValueError('Validation files changed after the paired result')
            if previous['checkpoints'][arm]!=ev.sha(work/f'{arm}-{step}.pt'):
                raise ValueError('The validation checkpoint no longer matches its paired result')
    current=provenance(split)
    if previous and any(previous['features'][key]!=current[key] for key in SHARED_SOURCES):
        raise ValueError('At least one test source differs from the frozen validation source')
    base,base_receipt=base_prediction(seed,step,args,split,source_sha)
    bank=train.get_bank(split,args.bank_mode,args.device)
    weights={};raw_hashes={};half_paths={}
    fit_features=previous['features'] if previous else current
    for arm in (('zero','real') if split=='val' else ('real',)):
        converter=converter_for(args.device,arm)
        model=expanded(source).to(args.device)
        recipe=dict(schema=1,source_sha=source_sha,fit_sha=roster_sha,graph_seed=seed,step=step,
                    arm=arm,fields=list(FIELDS),source_graph_fields=list(GRAPH_FIELDS),training_inputs=fit_features,
                    train_seed=adapt.SEED,epochs=adapt.EPOCHS,batch=adapt.BATCH,lr=adapt.LR,
                    lr_multiplier=10,ema=adapt.EMA,domain='validation')
        ck=work/f'{arm}-{step}.pt'
        if not ck.exists():
            if split!='val':raise FileNotFoundError(ck)
            log=adapt.finetune(model,roster,bank,args,converter_for=converter)
            domain.save(ck,dict(model=model.state_dict(),recipe=recipe,log=log))
        saved=torch.load(ck,map_location='cpu',weights_only=True)
        if saved['recipe']!=recipe:raise ValueError('Incompatible action adapter checkpoint')
        weights[arm]=ev.sha(ck)
        if previous and previous['checkpoints'][arm]!=weights[arm]:raise ValueError('Adapter checkpoint changed')
        model.load_state_dict(saved['model'],strict=True);del saved
        tag,raw,half=paths_for(seed,step,split,arm)
        train.predict(model,split,bank,tag,step,args,converter_for=converter)
        adapt.half_mix(base,raw,half,split)
        half_paths[arm]=half;raw_hashes[arm]=ev.sha(raw)
        del model
    if split=='val':
        report=measure(half_paths['real'],half_paths['zero'])
        report.update(source_sha=source_sha,source_prediction_sha=base_receipt['forecast_sha'],
                      graph_seed=seed,step=step,fit_sha=roster_sha,features=current,checkpoints=weights,
                      raw_predictions=raw_hashes,fields=list(FIELDS),source_graph_fields=list(GRAPH_FIELDS),branch=[.5,.5])
        passed=eligible(report)
        ev.write_report(report_path,report)
        print(report_path,'eligible',passed,'weight',report['shared_weight'],flush=True)
        for period in ('early','late'):
            dif=report['waves'][period]['paired']
            print(period,'vs public',dif['blend_real_vs_parent']['delta'],'vs zero',dif['blend_real_vs_blend_zero']['delta'],flush=True)
    else:
        dest=ev.HERE/f'submission-{name_for(seed)}-{step}.parquet'
        release=ev.build_test(half_paths['real'],dest,previous['shared_weight'])
        release.update(validation_report_sha=ev.sha(report_path),features=current,raw_forecast_sha=raw_hashes['real'],
                       checkpoint_sha=weights['real'],graph_source=base_receipt)
        ev.write_report(work/f'{step}-test-receipt.json',release);print(dest,release['sha256'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph-seed',type=int,choices=(42,666),default=42)
    parser.add_argument('--step',type=int,choices=graph.CHECKPOINTS,default=80)
    parser.add_argument('--split',choices=('val','test'),default='val')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--bank-mode',choices=('mmap','device'),default='mmap')
    parser.add_argument('--microbatch',type=int,default=64)
    parser.add_argument('--cuda-memory-gib',type=float)
    run(parser.parse_args())
