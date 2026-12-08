"""Learn matched residual rankings from distinct full-production r02 representations."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
from scipy.special import ndtri
import torch
from torch import nn

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.retrieval.measure import FIT_END, KEYS, R02, TUNE_END, VAL, load_scores
from experiments.target_039.terminal_mask.measure import SID


HERE = Path(__file__).resolve().parent
CACHE = Path('/tmp/avito-observation-neural-039')
MAX_AXES, SEED, BATCH = 32, 666, 64
ARMS = ('cca', 'shuffled_axes', 'pca')
SEED42 = HERE.parents[2] / 'solution/history-neural-fulltrain-r02/seed-42/pretrained.pt'
SEED666 = HERE.parents[2] / 'solution/history-neural-fulltrain-r02/seed-666/pretrained.pt'


def input_views(view_dir, cache):
    source = pl.scan_parquet(sorted((VAL/'impressions').glob('*.parquet')))
    raw = source.select(*KEYS,'target').explode('item_id','target').sort(KEYS).collect()
    meta = source.select('feed_id','user_id','timestamp').sort('feed_id').collect()
    cached = pl.read_parquet(cache/'validation.parquet').with_row_index('offset')
    frozen42 = pl.read_parquet(view_dir/'seed42-keys.parquet')
    if not cached.select(*KEYS,'target').equals(frozen42.select(*KEYS,'target')):
        raise ValueError('The two source views must represent the same exact candidate and label')
    ordered = cached.select(*KEYS,'target','offset').sort(KEYS)
    if not ordered.select(*KEYS,'target').equals(raw) or raw.height!=1389971:
        raise ValueError('View inputs disagree with the official validation keys')
    manifests=[json.loads(path.read_text()) for path in (cache/'manifest.json',view_dir/'seed42-manifest.json')]
    if manifests[0]['anchor_sha256']!=digest(SEED666) or manifests[1]['checkpoint_sha256']!=digest(SEED42):
        raise ValueError('Unexpected full-production checkpoints')
    if manifests[1]['keys_sha256']!=digest(view_dir/'seed42-keys.parquet'):
        raise ValueError('State extraction raw keys changed')
    if manifests[1]['hidden_sha256']!=digest(view_dir/'seed42-hidden.npy'):
        raise ValueError('Seed 42 representation file changed')
    hidden=[np.load(path,mmap_mode='r') for path in (cache/'validation.npy',view_dir/'seed42-hidden.npy')]
    if any(x.shape!=(len(raw),128) or x.dtype!=np.float32 for x in hidden):
        raise ValueError('Wrong matching view shapes')
    return ordered,meta,hidden


def covariance(hidden, fit_rows):
    n=len(fit_rows)
    stats=np.zeros((256,256),dtype=np.float64)
    means=np.zeros(256,dtype=np.float64)
    for left in range(0,n,16384):
        rows=fit_rows[left:left+16384]
        pair=np.concatenate([x[rows] for x in hidden],axis=1).astype(np.float64)
        means+=pair.sum(axis=0)
        stats+=pair.T @ pair
    means/=n
    stats=stats/n-np.outer(means,means)
    return means,stats


def select_projections(means, stats):
    within=(stats[:128,:128],stats[128:,128:])
    axes=[np.linalg.eigh(w) for w in within]
    transforms=[
        vectors / np.sqrt(values.clip(min=0)+.05*values.mean())[None,:]
        for values,vectors in axes
    ]
    white=(transforms[0] @ axes[0][1].T, transforms[1] @ axes[1][1].T)
    left,sv,right=np.linalg.svd(white[0]@stats[:128,128:]@white[1].T,full_matrices=False)
    cca = (white[0]@left[:,:MAX_AXES],white[1]@right.T[:,:MAX_AXES])
    pca = tuple(v[:,-MAX_AXES:][:,::-1] for v in transforms)
    return cca,pca,sv[:MAX_AXES]


def project(hidden,rows,means,maps):
    result = [np.empty((len(rows),MAX_AXES),dtype=np.float32) for _ in hidden]
    for take in range(0,len(rows),16384):
        slot=slice(take,take+16384)
        i=rows[slot]
        for j in range(2):
            center=means[j*128:(j+1)*128]
            result[j][slot]=(hidden[j][i]-center) @ maps[j]
    return result


def matching_order():
    rng=np.random.default_rng(SEED)
    candidate=np.arange(MAX_AXES)
    for a in range(0,MAX_AXES,8):
        block=np.arange(a,a+8)
        shuffle=rng.permutation(block)
        while (shuffle==block).any():
            shuffle=rng.permutation(block)
        candidate[a:a+8]=shuffle
    return candidate


def cross_view_corr(left,right,mask):
    a,b=(x[mask].astype(np.float64) for x in [left,right])
    a-=a.mean(axis=0)
    b-=b.mean(axis=0)
    den=np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    correlations=(a*b).sum(axis=0)/np.maximum(den,1e-9)
    return {'median':float(np.median(correlations)), 'min':float(correlations.min()), 'max':float(correlations.max()),
            'each':correlations.tolist()}


def prepare(view_dir, cache):
    raw,meta,hidden=input_views(view_dir, cache)
    feed,item,target=(raw[k].to_numpy() for k in (*KEYS,'target'))
    feeds,start,count=np.unique(feed,return_index=True,return_counts=True)
    np.testing.assert_array_equal(feeds,meta['feed_id'])
    fit=meta['timestamp'].to_numpy()<=FIT_END
    if (int(fit.sum()),int((~fit).sum()))!=(7543,6880):
        raise ValueError('Official temporal boundaries changed')
    is_fit=np.repeat(fit,count)
    original=np.empty(len(raw),dtype=np.float32)
    for select,is_train in [(is_fit,True),(~is_fit,False)]:
        score=load_scores(raw.filter(pl.Series(select)),is_train)
        ranks=np.column_stack([ordinal(feed[select],item[select],x) for x in score.T])
        original[select]=ordinal(feed[select],item[select],ranks.mean(1))
    archive=pl.read_parquet(R02/'ensemble-validation.parquet').sort(KEYS)
    if not archive.select(*KEYS,'target').equals(raw.filter(pl.Series(~is_fit)).select(*KEYS,'target')):
        raise ValueError('Archived ensemble must use exact official held keys and labels')
    np.testing.assert_array_equal(original[~is_fit],archive['score'])
    anchored=ndtri((original-.5)/np.repeat(count,count)).astype(np.float32)
    offsets=raw['offset'].to_numpy()
    center,cov=covariance(hidden,offsets[is_fit])
    cca,pca,singular=select_projections(center,cov)
    aa,bb=project(hidden,offsets,center,cca)
    xx,yy=project(hidden,offsets,center,pca)
    perm=matching_order()
    eval_early=np.repeat((~fit)&(meta['timestamp'].to_numpy()<=TUNE_END),count)
    eval_late=np.repeat(meta['timestamp'].to_numpy()>TUNE_END,count)
    geometry={'regularized_fit_singular_values':singular.tolist(),
              'fixed_shuffled_axes':perm.tolist(),
              'corr':{
                  k:{'cca':cross_view_corr(aa,bb,s),'shuffled_axes':cross_view_corr(aa,bb[:,perm],s),
                     'paired_pca_axis':cross_view_corr(xx,yy,s)}
                  for k,s in [('fit',is_fit),('early',eval_early),('late',eval_late)]}}
    X={
        'cca':np.concatenate([(aa+bb)*(.5**.5),np.abs(aa-bb)*(.5**.5)],axis=1),
        'shuffled_axes':np.concatenate([(aa+bb[:,perm])*(.5**.5),np.abs(aa-bb[:,perm])*(.5**.5)],axis=1),
        'pca':np.concatenate([xx,yy],axis=1),
    }
    for name,matrix in X.items():
        center=matrix[is_fit].mean(axis=0,dtype=np.float64).astype(np.float32)
        scale=matrix[is_fit].std(axis=0,dtype=np.float64).astype(np.float32).clip(1e-5)
        matrix-=center
        matrix/=scale
        np.clip(matrix,-10,10,out=matrix)
        if not np.isfinite(matrix).all():
            raise ValueError(f'Nonfinite projected representation {name}')
    return raw,meta,(start,count),fit,original,anchored,X,geometry


def grouped_listnet(logits,targets,groups,feeds):
    peak=logits.new_full((feeds,),-torch.inf)
    peak.scatter_reduce_(0,groups,logits.detach(),reduce='amax',include_self=True)
    centered=logits-peak[groups]
    total=logits.new_zeros(feeds).scatter_add_(0,groups,centered.exp())
    positive=logits.new_zeros(feeds).scatter_add_(0,groups,targets)
    value=logits.new_zeros(feeds).scatter_add_(0,groups,centered*targets)
    return total.log()-value/positive


def batches(feeds,starts,counts,shuffle):
    rng=np.random.default_rng(SEED)
    epochs=[rng.permutation(feeds) for _ in range(3)] if shuffle else [feeds]
    for index in epochs:
        for left in range(0,len(index),BATCH):
            chosen=index[left:left+BATCH]
            rows=np.concatenate([np.arange(starts[i],starts[i]+counts[i]) for i in chosen])
            yield chosen,rows,np.repeat(np.arange(len(chosen)),counts[chosen])


def train(train_feeds,starts,counts,anchor,y,x):
    torch.manual_seed(SEED)
    model=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    with torch.no_grad():
        test=torch.from_numpy(x[:64])
        log=torch.from_numpy(anchor[:64])
        if not torch.equal(model(test).squeeze(-1)+log,log):
            raise ValueError('All head initializations must exactly reproduce original logits')
    losses=[]
    for chosen,rows,groups in batches(train_feeds,starts,counts,True):
        inputs=torch.from_numpy(x[rows])
        base=torch.from_numpy(anchor[rows])
        labels=torch.from_numpy(y[rows])
        optimizer.zero_grad(set_to_none=True)
        result=base+model(inputs).squeeze(-1)
        loss=grouped_listnet(result,labels,torch.from_numpy(groups),len(chosen)).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    return model,{'updates':len(losses),'listnet':float(np.mean(losses)),
                  'parameters':sum(p.numel() for p in model.parameters())}


@torch.inference_mode()
def predict(model,x,anchor,mask):
    X=x[mask]
    result=np.empty(len(X),dtype=np.float32)
    h=model.eval()
    for left in range(0,len(X),8192):
        slot=slice(left,left+8192)
        result[slot]=h(torch.from_numpy(X[slot])).squeeze(-1).numpy()
    return anchor[mask]+result


def assess(raw,meta,counts,fit,original,predicted):
    mask=np.repeat(~fit,counts)
    labels=raw.filter(pl.Series(mask)).select(*KEYS,'target')
    y,f,i=(labels[k].to_numpy() for k in ('target',*KEYS))
    widths=counts[~fit]
    ids=meta['feed_id'].to_numpy()[~fit]
    gate=(51<=widths)&(widths<=119)
    stock=original[mask]
    initial=per_feed_ndcg(f,y,stock)[1]
    sid=pl.read_parquet(SID).sort('feed_id')
    np.testing.assert_array_equal(ids,sid['feed_id'])
    np.testing.assert_allclose(initial,sid['r02'],rtol=0,atol=1e-12)
    incumbent=np.where(gate,sid['deployment_behavioral'],initial)
    metrics={'r02':initial,'incumbent':incumbent}
    for name,score in predicted.items():
        rank=ordinal(f,i,score)
        metrics[name]=per_feed_ndcg(f,y,rank)[1]
        mixed=per_feed_ndcg(f,y,ordinal(f,i,3*stock+rank))[1]
        metrics[f'sid_{name}']=np.where(gate,incumbent,mixed)
    user=meta['user_id'].to_numpy()[~fit]
    groups=np.where(user>0,user,-ids.astype(np.int64)-1)
    early=meta['timestamp'].to_numpy()[~fit]<=TUNE_END
    pairs=[('cca','shuffled_axes'),('cca','pca'),('cca','r02'),
           ('sid_cca','sid_pca'),('sid_cca','sid_shuffled_axes'),('sid_cca','incumbent'),
           ('pca','r02'),('sid_pca','incumbent')]
    report={
        w:{'feeds':int(b.sum()),'ndcg':{k:float(a[b].mean()) for k,a in metrics.items()},
           'paired':{f'{a}_vs_{c}':paired_bootstrap((metrics[a]-metrics[c])[b],groups[b]) for a,c in pairs}}
        for w,b in [('early',early),('late',~early)]
    }
    return labels.with_columns(*(pl.Series(k,v) for k,v in predicted.items())),report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view-dir', type=Path, required=True, help='Frozen seed 42 candidate states')
    parser.add_argument('--cache', type=Path, default=CACHE, help='Existing frozen seed 666 candidate states')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=range(1, 8), default=4)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    started=time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    raw,meta,(starts,counts),fit,base,anchor,X,geometry=prepare(args.view_dir, args.cache)
    (output/'geometry.json').write_text(json.dumps(geometry,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'stage':'geometry','early_corr':geometry['corr']['early']['cca']['median'],
                      'late_corr':geometry['corr']['late']['cca']['median'],'time_s':time.monotonic()-started}),flush=True)
    train_feeds=np.flatnonzero(fit)
    mask=np.repeat(~fit,counts)
    y=raw['target'].to_numpy().astype(np.float32)
    if not np.isin(y,[0,1]).all() or (np.add.reduceat(y,starts)<1).any():
        raise ValueError('Original complete-feed labels must be binary with positives')
    records={}
    raw_pred={}
    for name in ARMS:
        model,records[name]=train(train_feeds,starts,counts,anchor,y,X[name])
        raw_pred[name]=predict(model,X[name],anchor,mask)
        print(json.dumps({'stage':name,**records[name]},allow_nan=False),flush=True)
    predictions,metrics=assess(raw,meta,counts,fit,base,raw_pred)
    predictions.write_parquet(output/'held-scores.parquet')
    report={'protocol_sha256':digest(HERE/'protocol.json'),'geometry':geometry,
            'fit_feeds':len(train_feeds),'checkpoint_sha256':[digest(p) for p in (SEED666,SEED42)],
            'fit_metadata':records,'validation':metrics,'logits_sha256':digest(output/'held-scores.parquet'),
            'elapsed_s':time.monotonic()-started}
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'state':'completed','elapsed_s':report['elapsed_s']}),flush=True)


if __name__=='__main__':
    main()
