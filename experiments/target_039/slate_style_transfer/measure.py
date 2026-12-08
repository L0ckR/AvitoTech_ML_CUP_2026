"""Test matched f4/f5 slate-statistic augmentation in ordinary production training."""

import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import polars as pl
from scipy.stats import wasserstein_distance
import torch
from torch import nn

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.induced_ranker.measure import batches_for, scores_for
from experiments.target_039.terminal_mask.measure import (
    ABSOLUTE_BOUNDS, ANCHOR, FEATURES, R02, SID, VAL, load_data, load_production,
)
from neural_data import collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END, TUNE_END

HERE = Path(__file__).resolve().parent
ARMS = ('r_style','p_style','untouched')
SEED = 666
STYLE_NAMES = ('f4','f5')


def hash_ids(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()


def features_for(data, cols):
    return data.features[:, cols].numpy().astype(np.float64)


def summaries(data, columns):
    f=features_for(data,columns)
    mean=np.add.reduceat(f,data.offsets[:-1],axis=0)/np.diff(data.offsets)[:,None]
    diff=f-np.repeat(mean,np.diff(data.offsets),axis=0)
    std=np.sqrt(np.add.reduceat(diff**2,data.offsets[:-1],axis=0)/np.diff(data.offsets)[:,None])
    return mean,std


def donor_indices(p,r,early):
    p_width,r_width=(np.diff(x.offsets) for x in (p,r))
    p_user,r_user=(x.feeds['user_id'].to_numpy() for x in (p,r))
    rng=np.random.default_rng(SEED)
    pp=np.full(len(p),-1,dtype=int)
    rr=np.full(len(p),-1,dtype=int)
    for width in np.unique(p_width):
        source=np.flatnonzero(p_width==width)
        target=early[r_width[early]==width]
        if len(source)<2 or not len(target):
            continue
        for i in source:
            source_options=source[(source!=i)&((p_user[i]<=0)|(p_user[source]!=p_user[i]))]
            target_options=target[(p_user[i]<=0)|(r_user[target]!=p_user[i])]
            if len(source_options) and len(target_options):
                pp[i]=rng.choice(source_options)
                rr[i]=rng.choice(target_options)
    return pp,rr


def style(p, source, donor, donor_stats, columns, differences):
    output=copy(p)
    output.features=p.features.clone()
    p_mean,p_sd=source
    d_mean,d_sd=donor_stats
    ratio_clipped=0
    order_equal=0
    eligible=np.flatnonzero(donor>=0)
    for i in eligible:
        a,b=p.offsets[i:i+2]
        values=p.features[a:b,columns].numpy().astype(np.float64)
        original_diff=p.features[a:b,differences].numpy()
        restored=values-p_mean[i]
        np.testing.assert_allclose(restored,original_diff,atol=2e-7,rtol=0)
        safe=p_sd[i]>1e-6
        ratio=np.divide(d_sd[donor[i]],p_sd[i],out=np.ones(2),where=safe)
        ratio_clipped+=int(((ratio<.125)|(ratio>8)).sum())
        scale=.5+.5*np.clip(ratio,.125,8)
        changed=restored*scale[None,:]+(.5*p_mean[i]+.5*d_mean[donor[i]])[None,:]
        transformed=changed.astype(np.float32)
        original_order=np.argsort(values,axis=0,kind='stable')
        new_order=np.argsort(transformed,axis=0,kind='stable')
        sorted_original=np.take_along_axis(values,original_order,axis=0)
        sorted_new=np.take_along_axis(transformed,original_order,axis=0)
        # An affine map with positive slope preserves order. Check float32
        # storage separately because rounding can merge nearby raw values.
        if (np.diff(sorted_new,axis=0)<0).any() or not (np.diff(sorted_new,axis=0)[np.diff(sorted_original,axis=0)==0]==0).all():
            raise ValueError('Affine style should preserve candidate order and existing ties')
        order_equal+=int(np.array_equal(original_order,new_order))
        output.features[a:b,columns]=torch.from_numpy(transformed)
        centered=transformed.astype(np.float64)-transformed.mean(axis=0,dtype=np.float64)
        output.features[a:b,differences]=torch.from_numpy(centered.astype(np.float32))
    allowed=set(columns+differences)
    others=[i for i in range(p.features.shape[1]) if i not in allowed]
    if not torch.equal(p.features[:,others],output.features[:,others]):
        raise ValueError('The augmentation altered unexpected model features')
    return output, {'matched_feeds':len(eligible),'full_float32_order_equal':order_equal,'ratio_clipped':ratio_clipped}


def measure_styles(p,r,early):
    columns=[p.feature_names.index(k) for k in STYLE_NAMES]
    diffs=[p.feature_names.index(f'{k}_feed_diff') for k in STYLE_NAMES]
    source=summaries(p,columns)
    target=summaries(r,columns)
    pp,rr=donor_indices(p,r,early)
    if not np.array_equal(pp>=0,rr>=0):
        raise ValueError('Competing style arms must have the same matched support')
    match=rr>=0
    if int(match.sum())==0:
        raise ValueError('No compatible source/target styles available')
    outputs={}
    details={}
    for name,ids,donor_stats in [('p_style',pp,source),('r_style',rr,target)]:
        outputs[name],details[name]=style(p,source,ids,donor_stats,columns,diffs)
    outputs['untouched']=p
    bank=np.concatenate([target[0][rr[match]],target[1][rr[match]]],axis=1)
    for name,part in outputs.items():
        current=summaries(part,columns)
        stats=np.concatenate([current[0][match],current[1][match]],axis=1)
        details.setdefault(name,{})
        details[name]['raw_wasserstein_to_same_r_donor_pool']={
            key:float(wasserstein_distance(stats[:,i],bank[:,i]))
            for i,key in enumerate(('mean_f4','mean_f5','std_f4','std_f5'))
        }
    return outputs,details


def training(arms, inputs, schedule, stage, bias=None):
    start=time.monotonic()
    optimizers={k:torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.01) for k,m in arms.items()}
    logs={k:[] for k in arms}
    bounds=torch.as_tensor(ABSOLUTE_BOUNDS) if bias is not None else None
    for model in arms.values():
        model.train()
    for step,ids in enumerate(schedule):
        baseline=collate_feeds([inputs['untouched'][int(i)] for i in ids])
        for name,model in arms.items():
            if inputs[name] is inputs['untouched']:
                batch=baseline
            else:
                changed=[inputs[name][int(i)]['candidate_features'] for i in ids]
                padded=torch.nn.utils.rnn.pad_sequence(changed,batch_first=True)
                batch={**baseline,'candidate_features':padded}
            torch.manual_seed(SEED+stage*100_000+step)
            optimizers[name].zero_grad(set_to_none=True)
            logits=model(batch)
            if bias is not None:
                logits=logits+bias[torch.bucketize(batch['position'].contiguous(),bounds)]
            loss=ranking_loss(logits,batch['target'],batch['candidate_padding'],'listnet')
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite batch, {stage} {step} {name}')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizers[name].step()
            logs[name].append(float(loss.detach()))
        if (step+1)%16==0:
            print(json.dumps({'stage':stage,'updates':step+1,'elapsed_s':time.monotonic()-start}),flush=True)
    ids=inputs['untouched'].feeds['feed_id'].to_numpy()[np.concatenate(schedule)]
    return {'actual_steps':{k:len(v) for k,v in logs.items()}, 'log_loss':{k:float(np.mean(v)) for k,v in logs.items()},
            'feeds':len(ids), 'ordered_feeds_sha256':hash_ids(ids),'wall_s':time.monotonic()-start}


def evaluate(data, forecast):
    ref=pl.read_parquet(R02).sort('feed_id','item_id')
    feed,item,y=(ref[k].to_numpy() for k in ('feed_id','item_id','target'))
    ids,c=np.unique(feed,return_counts=True)
    meta=data.feeds.filter(pl.col('timestamp')>FIT_END).sort('feed_id')
    np.testing.assert_array_equal(meta['feed_id'],ids)
    sid=pl.read_parquet(SID).sort('feed_id')
    np.testing.assert_array_equal(sid['feed_id'],ids)
    base=ordinal(feed,item,ref['score'].to_numpy())
    metrics={'r02':per_feed_ndcg(feed,y,base)[1]}
    np.testing.assert_allclose(metrics['r02'],sid['r02'],rtol=0,atol=1e-12)
    gate=(51<=c)&(c<=119)
    metrics['incumbent']=np.where(gate,sid['deployment_behavioral'],metrics['r02'])
    for name,frame in forecast.items():
        if not frame.select('feed_id','item_id','target').equals(ref.select('feed_id','item_id','target')):
            raise ValueError('Exact validation keys and labels should match r02')
        rank=ordinal(feed,item,frame['score'].to_numpy())
        metrics[name]=per_feed_ndcg(feed,y,rank)[1]
        blend=ordinal(feed,item,3*base+rank)
        metrics[f'sid_{name}']=np.where(gate,metrics['incumbent'],per_feed_ndcg(feed,y,blend)[1])
    early=meta['timestamp'].to_numpy()<=TUNE_END
    user=meta['user_id'].to_numpy()
    groups=np.where(user>0,user,-ids-1)
    pairs=[('r_style','p_style'),('r_style','untouched'),('r_style','r02'),('p_style','untouched'),
           ('sid_r_style','sid_p_style'),('sid_r_style','sid_untouched'),('sid_r_style','incumbent')]
    return {
        name:{'ndcg':{n:float(v[mask].mean()) for n,v in metrics.items()},
              'paired':{f'{a}_vs_{b}':paired_bootstrap((metrics[a]-metrics[b])[mask],groups[mask]) for a,b in pairs}}
        for name,mask in [('early',early),('late',~early)]
    }


def run(output, threads, only_check=False):
    started=time.monotonic()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    config=torch.load(ANCHOR,weights_only=True,map_location='cpu')
    with TemporaryDirectory(prefix='official-p-fit-') as scratch:
        p,parts=load_production(config,Path(scratch),512)
    r=load_data(VAL,FEATURES,config)
    p_ts,r_ts=(d.feeds['timestamp'].to_numpy() for d in (p,r))
    if len(p)!=2048 or p_ts.max()>=r_ts.min() or p.positions is None or r.positions is not None:
        raise ValueError('Expected properly timed official P and R input contracts')
    early,held=np.flatnonzero(r_ts<=FIT_END),np.flatnonzero(r_ts>FIT_END)
    if (len(early),len(held))!=(7543,6880):
        raise ValueError('Original chronological waves changed')
    variants,stats=measure_styles(p,r,early)
    (output/'preflight.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'phase':'preflight','stats':stats,'elapsed_s':time.monotonic()-started}),flush=True)
    if only_check:
        return
    phase_p=batches_for(p,np.arange(len(p)),SEED)
    chosen=np.random.default_rng(SEED).choice(early,1024,replace=False)
    phase_r=batches_for(r,chosen,SEED+1)
    if len(phase_p)!=64 or len(phase_r)!=32:
        raise ValueError('Optimizer schedule changed')
    original=json.loads(ANCHOR.with_name('run.json').read_text())['pretraining']
    if original['position_upper_bounds']!=list(ABSOLUTE_BOUNDS):
        raise ValueError('Position offsets differ from the common checkpoint')
    bias=torch.tensor(original['position_bias'],dtype=torch.float32)
    arms={}
    for name in ARMS:
        model=HistoryRanker(**config['model_params'])
        model.load_state_dict(config['state_dict'],strict=True)
        arms[name]=model
    p_train=training(arms,variants,phase_p,0,bias)
    r_train=training(arms,{name:r for name in ARMS},phase_r,1)
    forecast,wall=scores_for(arms,r,held,output)
    outcome={
        'protocol_sha256':digest(HERE/'protocol.json'),'source_checkpoint_sha256':digest(ANCHOR),'parts':parts,
        'candidate_feature_stats':stats,'production':p_train,'randomized':r_train,
        'forward_seconds':wall,'validation':evaluate(r,forecast),'elapsed_s':time.monotonic()-started,
        'prediction_sha256':{k:digest(output/f'{k}-validation.parquet') for k in ARMS},
    }
    (output/'report.json').write_text(json.dumps(outcome,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'phase':'complete','elapsed_s':outcome['elapsed_s']}),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=range(1, 8), default=5)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    run(args.output_dir, args.threads, only_check=args.preflight_only)
