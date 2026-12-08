"""Compare fixed checkpoints across production volume and randomized fit stages."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import polars as pl
import torch
from experiments.neural_fulltrain_20261117.compare import KEYS, digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.checkpoint_bridge.measure import official_inputs, model_of, sorted_scores, RAW, FEATURES
from neural_data import FeedData
from neural_train import FIT_END, TUNE_END, predictions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R02 = Path('/tmp/avito-fulltrain/results/train-r02')
OLD = ROOT / 'solution/history-neural-production'
PRIOR = ROOT / 'solution/item_priors.parquet'
WARM = Path('/tmp/avito-fulltrain/target-039-results')
BRIDGE = Path('/tmp/avito-checkpoint-bridge-039/raw-validation.parquet')
SID = ROOT / 'solution/sid-next-item-20261118/per_feed.parquet'
ORIGINAL_R02_P = '894455fd3bf6ba44fa7b86ba4db5e68c64e48be8c459b95f45d898977042fdc3'


@dataclass
class Model:
    checkpoint: Path
    run: Path
    training: Path | None = None


def bridge_sha():
    check = json.loads((HERE.parent / 'checkpoint_bridge/results.json').read_text())
    source_sha = digest(BRIDGE)
    if check['parents']['p']['sha256'] != ORIGINAL_R02_P or check['raw_validation']['sha256'] != source_sha:
        raise ValueError('Base P logits differ from the verified checkpoint bridge output')
    return source_sha


def infer_p(official):
    models = {
        'old_P': Model(OLD/'pretrained.pt', OLD/'run.json'),
        'density_control_P': Model(WARM/'density-039-v2/production/control/warm.pt',
                                   WARM/'density-039-v2/runs/control/run.json',
                                   WARM/'density-039-v2/production/control/production.json'),
        'depth2_control_P': Model(WARM/'depth-039/production/depth2/warm.pt',
                                  WARM/'depth-039/runs/depth2/run.json',
                                  WARM/'depth-039/production/depth2/production.json'),
    }
    archive_source=R02/'seed-666'/'pretrained.pt'
    if digest(archive_source)!=ORIGINAL_R02_P:
        raise ValueError('Wrong ancestral seed-666 P checkpoint')
    expected_r02=torch.load(archive_source,weights_only=True,map_location='cpu')
    source_sha = bridge_sha()
    source = pl.read_parquet(BRIDGE).rename({'p':'score'})
    out = {'full_P': sorted_scores(source, official)}
    receipts = {
        'full_P':{'checkpoint_sha256':ORIGINAL_R02_P,'source_logit_file_sha256':source_sha},
    }
    data=FeedData(RAW,features=FEATURES,prior_table=PRIOR,feature_names=expected_r02['feature_names'],
                  history_limit=expected_r02['model_params']['history_limit'])
    held=np.flatnonzero(data.feeds['timestamp'].to_numpy()>FIT_END)
    size, history = np.diff(data.offsets)[held], np.diff(data.history_offsets)[held]
    order=held[np.lexsort((size,history//16))]
    earliness=official['tuning'].to_numpy()
    early_labels=official['target'].to_numpy()[earliness]
    early_feeds=official['feed_id'].to_numpy()[earliness]
    early_items=official['item_id'].to_numpy()[earliness]
    for tag, source in models.items():
        start=time.monotonic()
        run=json.loads(source.run.read_text())
        args=SimpleNamespace(batch_size=24,device='cpu')
        state=torch.load(source.checkpoint,weights_only=True,map_location='cpu')
        if any(state[k]!=expected_r02[k] for k in ('model_params','feature_names')):
            raise ValueError(f'Published weights differ from the original dense r02 architecture: {tag}')
        fingerprint=digest(source.checkpoint)
        row={'checkpoint_sha256':fingerprint,'archived_run_sha256':digest(source.run),
             'same_normalization_as_archive_full_P':state['normalization']==expected_r02['normalization']}
        if source.training is not None:
            train=json.loads(source.training.read_text())
            if run['initial_checkpoint_sha256']!=fingerprint or train.get('source_checkpoint_sha256',train.get('checkpoint_sha256'))!=ORIGINAL_R02_P:
                raise ValueError(f'Mismatched warmed checkpoint provenance: {tag}')
            row.update(production_feed_exposures=train['counts']['feeds'],
                       production_shards=train['counts']['parts'],
                       optimizer_steps=train['steps']-train['skipped_scaler_steps'])
        else:
            row.update(unique_production_feeds=run['pretraining']['feeds'],
                       production_epochs=run['config']['pretrain_epochs'],
                       production_feed_exposures=run['pretraining']['feeds']*run['config']['pretrain_epochs'],
                       randomized_selected_epoch=run['selected_epoch'])
        data.set_normalization(state['normalization'])
        raw=predictions(model_of(state),data,order,args)
        out[tag]=sorted_scores(raw,official)
        early=per_feed_ndcg(early_feeds,early_labels,ordinal(early_feeds,early_items,out[tag][earliness]))[1].mean()
        expected=run['history'][0]['tuning']['ndcg']
        row.update(elapsed_s=time.monotonic()-start,cpu_early_ndcg=float(early),archive_early_ndcg=expected,
                   delta_early_ndcg_to_record=float(early-expected))
        if abs(early-expected)>2e-4:
            raise ValueError(f'CPU inference fails published epoch-0 score for {tag}: {early} vs {expected}')
        receipts[tag]=row
        print(json.dumps({'phase':tag,**row}),flush=True)
    return out,receipts


def comparison(meta,official,raw):
    feed,item,y=(official[k].to_numpy() for k in (*KEYS,'target'))
    ids,counts=np.unique(feed,return_counts=True)
    np.testing.assert_array_equal(ids,meta['feed_id'])
    metrics={name:per_feed_ndcg(feed,y,ordinal(feed,item,values))[1] for name,values in raw.items()}
    side=pl.read_parquet(SID).sort('feed_id')
    np.testing.assert_array_equal(ids,side['feed_id'])
    np.testing.assert_allclose(metrics['r02_ensemble'],side['r02'],rtol=0,atol=1e-12)
    metrics['incumbent']=np.where((counts>=51)&(counts<=119),side['deployment_behavioral'],metrics['r02_ensemble'])
    wave=meta['timestamp'].to_numpy()<=TUNE_END
    user=meta['user_id'].to_numpy()
    groups=np.where(user>0,user,-ids-1)
    contrasts=[('full_P','old_P'),('full_R','old_R'),('old_R','old_P'),('full_R','full_P'),
               ('density_control_P','full_P'),('depth2_control_P','full_P'),('event_broad_P','full_P')]
    reports={}
    for name, select in [('early',wave),('late',~wave)]:
        results={}
        for segment,rows in [('all',np.ones_like(wave)),('short',counts<=50),('mid',(counts>=51)&(counts<=119)),('long',counts>=120)]:
            keep=select&rows
            results[segment]={
                'feeds':int(keep.sum()),
                'ndcg':{k:float(x[keep].mean()) for k,x in metrics.items()},
                'paired':{f'{a}_vs_{b}':paired_bootstrap((metrics[a]-metrics[b])[keep],groups[keep]) for a,b in contrasts},
                'stage_difference_in_differences':paired_bootstrap(((metrics['full_R']-metrics['full_P'])-(metrics['old_R']-metrics['old_P']))[keep],groups[keep]),
            }
        reports[name]=results
    return reports


def archive_prediction_paths():
    paths = {
        'old_R': OLD / 'validation_predictions.parquet',
        'full_R': R02 / 'seed-666/validation_predictions.parquet',
        'r02_ensemble': R02 / 'ensemble-validation.parquet',
        'event_broad_P': WARM / 'randomized-stability-039/runs/broad-full/validation-epoch-0.parquet',
    }
    event = paths['event_broad_P']
    trace = json.loads(event.with_name('run.json').read_text())
    if trace['seed'] != 666 or trace['parent'] != 'broad' or trace['score_files'][event.name] != digest(event):
        raise ValueError('Event epoch-zero logits do not match the checked seed-666 production output')
    return paths


def replay(report_path, logits_path):
    report = json.loads(report_path.read_text())
    if report['raw_scores_sha256'] != digest(logits_path) or report['protocol_sha256'] != digest(HERE / 'protocol.json'):
        raise ValueError('Original protocol or raw logits changed')
    paths = archive_prediction_paths()
    if report['archived_predictions_sha256'] != {tag: digest(path) for tag, path in paths.items()}:
        raise ValueError('Historical archived predictions changed')
    if report['actual_sources']['full_P']['source_logit_file_sha256'] != bridge_sha():
        raise ValueError('Archived base P scores changed')

    meta, truth = official_inputs()
    logits = pl.read_parquet(logits_path)
    if not logits.select(*truth.columns).equals(truth):
        raise ValueError('Saved logits differ from official temporal keys or labels')
    score_columns = [key for key in logits.columns if key not in truth.columns]
    raw = {key: logits[key].to_numpy() for key in score_columns}
    if comparison(meta, truth, raw) != report['holdout']:
        raise ValueError('Metric and paired interval replay differs from the archived report')
    print(f'Reproduced all held-out metrics and intervals on {len(truth):,} exact candidate rows.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='JSON report path')
    parser.add_argument('--logits', type=Path, required=True, help='Raw Parquet logits outside the repository')
    parser.add_argument('--threads', type=int, choices=range(1, 8), default=4)
    parser.add_argument('--replay', action='store_true', help='Verify an existing report from saved logits instead of scoring models')
    args = parser.parse_args()
    if args.replay:
        replay(args.output, args.logits)
        return

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    started=time.monotonic()
    meta,official=official_inputs()
    raw,metadata=infer_p(official)
    predictions_path=archive_prediction_paths()
    for tag,path in predictions_path.items():
        raw[tag]=sorted_scores(pl.read_parquet(path),official)
    args.logits.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    official.with_columns(*(pl.Series(k,v) for k,v in raw.items())).write_parquet(args.logits,compression='zstd')
    scores=comparison(meta,official,raw)
    old_count=98458
    full_count=3151208
    target_gap=.39-.3712389451
    gain=scores['late']['all']['paired']['full_R_vs_old_R']['delta_ndcg']
    scenarios={}
    for description,multiplier in [('unique_source_feeds',full_count/old_count),('source_feed_exposures',full_count/(3*old_count))]:
        scenarios[description]={'historical_obs_ratio':multiplier,
                                'extra_loglinear_multiplier_to_equal_public_gap_size': math.exp(math.log(multiplier)*target_gap/gain)}
    outcome={
        'scope':'Descriptive stage attribution. Old16 vs full512 changes volume, shuffling, passes, prior treatment and precision. No fitted scaling law.',
        'protocol_sha256':digest(HERE/'protocol.json'),'actual_sources':metadata,
        'archived_predictions_sha256':{tag:digest(p) for tag,p in predictions_path.items()},
        'raw_scores_sha256':digest(args.logits),'holdout':scores,
        'extrapolation_scenario_only':scenarios,'elapsed_s':time.monotonic()-started,
    }
    args.output.write_text(json.dumps(outcome,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'state':'completed','elapsed_s':outcome['elapsed_s']}),flush=True)


if __name__=='__main__':
    main()
