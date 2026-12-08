"""Learn contextual residual scores from archived supervised tree paths."""

import argparse
import json
import math
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import ndtri
import torch
from torch import nn

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.cross_seed_latents.measure import batches, grouped_listnet
from experiments.target_039.retrieval.measure import FIT_END, KEYS, OOF, R02, TUNE_END, VAL, load_scores
from experiments.target_039.terminal_mask.measure import SID
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = Path('/tmp/avito-observation-neural-039')
FEATURES = Path('/tmp/avito-ml-cup-2026/prep-r01-output/features/val')
MODEL = ROOT / 'solution/lightgbm.txt'
ANCHOR = ROOT / 'solution/history-neural-fulltrain-r02/seed-666/pretrained.pt'
SEED = 666
BLOCK = 8
EMBED = 16
WIDTH = 64
ARMS = ('true_leaf','shuffled_leaf','dense_only')


def leaf_values(node, values):
    if 'leaf_index' in node:
        values[node['leaf_index']]=node['leaf_value']
    else:
        leaf_values(node['left_child'],values)
        leaf_values(node['right_child'],values)


def read_tree(data):
    known=json.loads((OOF/'run.json').read_text())['tree_model_hashes']
    if digest(MODEL)!=known[MODEL.name]:
        raise ValueError('Unexpected release tree fingerprint')
    training=json.loads(MODEL.with_name('report.json').read_text())['training']['lightgbm_binned']
    tree=lgb.Booster(model_file=str(MODEL))
    if tree.num_trees()!=training['trees'] or not training['shards'] or 'pos' in tree.feature_name():
        raise ValueError('Expected a fixed pure production tree without P positions as inputs')
    x=data.select(pl.col(tree.feature_name()).cast(pl.Float32)).to_numpy()
    info=tree.dump_model()['tree_info']
    count=np.array([t['num_leaves'] for t in info])
    offsets=np.r_[0,np.cumsum(count)[:-1]]
    vocabulary=int(count.sum())
    ids=np.empty((len(x),len(count)),dtype=np.uint16)
    scores=np.empty(len(x),dtype=np.float32)
    leaf_weights=np.full((len(info),int(count.max())),np.nan,dtype=np.float64)
    for j,ti in enumerate(info):
        leaf_values(ti['tree_structure'],leaf_weights[j])
    if vocabulary>=65536 or not np.isfinite(leaf_weights[:,:count.min()]).all():
        raise ValueError('Unexpected leaf vocabulary')

    maximum_parity_error=0.
    for a in range(0,len(x),65536):
        slot=slice(a,a+65536)
        points=x[slot]
        index=tree.predict(points,pred_leaf=True,num_threads=4)
        actual=tree.predict(points,raw_score=True,num_threads=4)
        if ((index<0)|(index>=count[None,:])).any():
            raise ValueError('Leaf route index exceeds its own tree')
        replay=leaf_weights[np.arange(len(count))[None,:],index].sum(axis=1)
        maximum_parity_error=max(maximum_parity_error,float(np.max(np.abs(replay-actual))))
        if not np.isfinite(actual).all() or not np.isfinite(replay).all() or maximum_parity_error>1e-9:
            raise ValueError('Leaf IDs do not reproduce the released tree output')
        ids[slot]=index+offsets[None,:]
        scores[slot]=actual.astype(np.float32)
    return x,scores,ids,vocabulary,{
        'trees':len(info),'codebook_size':vocabulary,'scalar_replay_maximum_abs':maximum_parity_error,
        'production_candidate_rows':training['candidate_rows'],'production_shards':len(training['shards']),
    }


def shuffle_paths(feed,item,score,leaves,starts,counts):
    rng=np.random.default_rng(SEED)
    donor=np.arange(len(leaves))
    for a,n in zip(starts,counts):
        slot=slice(a,a+n)
        order=a+np.lexsort((item[slot],score[slot]))
        for k in range(0,len(order),BLOCK):
            close=order[k:k+BLOCK]
            if len(close)>1:
                permutation=rng.permutation(close)
                donor[permutation]=np.roll(permutation,1)
    if not np.array_equal(feed,feed[donor]):
        raise ValueError('Leaf shuffle should keep complete within-feed marginals')
    swapped=leaves[donor]
    changed=np.any(leaves!=swapped,axis=1)
    diff=np.abs(score-score[donor])
    return swapped, {
        'reachable_pairs':int((donor!=np.arange(len(donor))).sum()),
        'differing_path_rows':int(changed.sum()),
        'differing_path_share':float(changed.mean()),
        'mean_abs_donor_logit_gap':float(diff.mean()),
        'p90_abs_donor_logit_gap':float(np.quantile(diff,.9)),
    }


def load_data(cache_dir):
    raw=pl.scan_parquet(sorted((VAL/'impressions').glob('*.parquet')))
    meta=raw.select('feed_id','timestamp','user_id').sort('feed_id').collect()
    truth=raw.select(*KEYS,'target').explode('item_id','target').sort(KEYS).collect()
    prepared=pl.read_parquet(sorted(FEATURES.glob('*.parquet'))).sort(KEYS)
    if not truth.equals(prepared.select(*KEYS,'target')):
        raise ValueError('Prepared values do not use the exact official keys and targets')
    saved=pl.read_parquet(cache_dir/'validation.parquet').with_row_index('h_idx').sort(KEYS)
    if not truth.equals(saved.select(*KEYS,'target')):
        raise ValueError('Archived neural features do not use exact keys and labels')
    cache=json.loads((cache_dir/'manifest.json').read_text())
    if cache['anchor_sha256']!=digest(ANCHOR):
        raise ValueError('Expected original P feature cache')

    feed,item,y=(truth[k].to_numpy() for k in (*KEYS,'target'))
    feeds,starts,counts=np.unique(feed,return_index=True,return_counts=True)
    if tuple(map(len,(truth,feeds)))!=(1389971,14423) or not np.isin(y,[0,1]).all() or (np.add.reduceat(y,starts)<1).any():
        raise ValueError('Official binary supervision and complete slate layout required')
    np.testing.assert_array_equal(feeds,meta['feed_id'])
    fit=meta['timestamp'].to_numpy()<=FIT_END
    if fit.sum()!=7543:
        raise ValueError('Official R fit feed split changed')
    fit_rows=np.repeat(fit,counts)

    anchor=np.empty(len(truth),dtype=np.float32)
    for rows,is_fit in [(fit_rows,True),(~fit_rows,False)]:
        raw_scores=load_scores(truth.filter(pl.Series(rows)),is_fit)
        rank=np.column_stack([ordinal(feed[rows],item[rows],x) for x in raw_scores.T]).mean(axis=1)
        anchor[rows]=ordinal(feed[rows],item[rows],rank)
    archive=pl.read_parquet(R02/'ensemble-validation.parquet').sort(KEYS)
    if not archive.select(*KEYS,'target').equals(truth.filter(pl.Series(~fit_rows))):
        raise ValueError('Archive release ranking does not match held keys')
    np.testing.assert_array_equal(archive['score'],anchor[~fit_rows])
    logits=ndtri((anchor-.5)/np.repeat(counts,counts)).astype(np.float32)
    tree_input,score,leaves,vocabulary,tree_meta=read_tree(prepared)
    permutation,perm_meta=shuffle_paths(feed,item,score,leaves,starts,counts)
    del prepared

    hid=np.load(cache_dir/'validation.npy',mmap_mode='r')
    if hid.shape!=(len(truth),128) or hid.dtype!=np.float32:
        raise ValueError('Wrong shape of the frozen r02 readout')
    c=saved['h_idx'].to_numpy()
    model=torch.load(ANCHOR,map_location='cpu',weights_only=True)['state_dict']
    subset=np.linspace(0,len(c)-1,1024,dtype=int)
    recovered=hid[c[subset]]@model['head.6.weight'].numpy().ravel()+model['head.6.bias'].numpy()
    np.testing.assert_allclose(recovered,saved['raw'].to_numpy()[subset],rtol=0,atol=2e-6)
    lr=ordinal(feed,item,score)
    tree_rank=ndtri((lr-.5)/np.repeat(counts,counts)).astype(np.float32)
    dense=np.column_stack([hid[c],np.nan_to_num(tree_input),score,tree_rank]).astype(np.float32)
    debug={'tree':tree_meta,'shuffle':perm_meta}
    return truth,meta,starts,counts,fit,anchor,logits,dense,leaves,permutation,vocabulary,debug


class Head(nn.Module):
    def __init__(self, dense_dim, vocab, width, use_leaves):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(dense_dim,width),nn.GELU())
        self.out=nn.Linear(width,1)
        self.leaf=nn.EmbeddingBag(vocab,EMBED,mode='sum') if use_leaves else None
        if self.leaf is not None:
            self.gate=nn.Linear(width,EMBED)
            nn.init.zeros_(self.leaf.weight)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x,codes):
        hidden=self.project(x)
        result=self.out(hidden).squeeze(-1)
        if self.leaf is not None:
            vector=self.leaf(codes)/math.sqrt(codes.shape[1])
            result=result+(torch.tanh(self.gate(hidden))*vector).sum(dim=-1)/math.sqrt(EMBED)
        return result


def fit(arm, dense, labels, feed_part, starts, counts, logits, codes):
    model=arm
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    losses=[]
    for chosen,ix,groups in batches(feed_part,starts,counts,True):
        s=torch.from_numpy(logits[ix])
        x=torch.from_numpy(dense[ix])
        leaf=torch.from_numpy(codes[ix].astype(np.int64)) if codes is not None else None
        if not losses:
            with torch.inference_mode():
                if not torch.equal(model(x,leaf)+s,s):
                    raise ValueError('The residual must start exactly at the common order')
        optimizer.zero_grad(set_to_none=True)
        pred=s+model(x,leaf)
        loss=grouped_listnet(pred,torch.from_numpy(labels[ix]),torch.from_numpy(groups),len(chosen)).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    return {'updates':len(losses),'mean_fit_listnet':float(np.mean(losses)),
            'parameters':sum(p.numel() for p in model.parameters())}


@torch.inference_mode()
def predict(arm,dense,logits,codes,rows):
    result=np.empty(len(rows),dtype=np.float32)
    for i in range(0,len(rows),8192):
        slot=slice(i,i+8192)
        idx=rows[slot]
        code=torch.from_numpy(codes[idx].astype(np.int64)) if codes is not None else None
        result[slot]=logits[idx]+arm(torch.from_numpy(dense[idx]),code).numpy()
    return result


def evaluate(truth,meta,hold,counts,full_anchor,pred):
    n=np.flatnonzero(np.repeat(hold,counts))
    held=truth[n]
    feed,item,y=(held[k].to_numpy() for k in (*KEYS,'target'))
    ids=meta['feed_id'].to_numpy()[hold]
    reference=full_anchor[n]
    r02=per_feed_ndcg(feed,y,reference)[1]
    side=pl.read_parquet(SID).sort('feed_id')
    np.testing.assert_array_equal(side['feed_id'],ids)
    np.testing.assert_allclose(r02,side['r02'],rtol=0,atol=1e-12)
    gate=(51<=counts[hold])&(counts[hold]<=119)
    current=np.where(gate,side['deployment_behavioral'],r02)
    scores={'r02':r02,'incumbent':current}
    for name,arg in pred.items():
        rank=ordinal(feed,item,arg)
        scores[name]=per_feed_ndcg(feed,y,rank)[1]
        mixed=per_feed_ndcg(feed,y,ordinal(feed,item,3*reference+rank))[1]
        scores[f'sid_{name}']=np.where(gate,current,mixed)
    user=meta['user_id'].to_numpy()[hold]
    groups=np.where(user>0,user,-ids.astype(np.int64)-1)
    early=meta['timestamp'].to_numpy()[hold]<=TUNE_END
    pairs=[('true_leaf','shuffled_leaf'),('true_leaf','dense_only'),('true_leaf','r02'),('sid_true_leaf','sid_shuffled_leaf'),
           ('sid_true_leaf','sid_dense_only'),('sid_true_leaf','incumbent'),('sid_dense_only','incumbent')]
    return held.with_columns(*(pl.Series(k,v) for k,v in pred.items())),{
        label:{'feeds':int(mask.sum()),'ndcg':{k:float(a[mask].mean()) for k,a in scores.items()},
               'paired':{f'{a}_vs_{b}':paired_bootstrap((scores[a]-scores[b])[mask],groups[mask]) for a,b in pairs}}
        for label,mask in [('early',early),('late',~early)]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=CACHE, help='Frozen seed-666 readout representations')
    parser.add_argument('--threads', type=int, choices=range(1, 8), default=4)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    started=time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    truth,meta,starts,counts,train,anchor,logits,dense,leaves,placebo,vocab,debug=load_data(args.cache)
    print(json.dumps(dict(stage='leaf_preflight',elapsed_s=time.monotonic()-started,**debug)),flush=True)
    tr=np.repeat(train,counts)
    mean=dense[tr].mean(axis=0,dtype=np.float64).astype(np.float32)
    sd=dense[tr].std(axis=0,dtype=np.float64).astype(np.float32).clip(1e-5)
    dense-=mean
    dense/=sd
    np.clip(dense,-10,10,out=dense)
    if not np.isfinite(dense).all():
        raise ValueError('Unexpected nonfinite trained head input')
    use=np.flatnonzero(train)
    held=np.flatnonzero(~tr)
    y=truth['target'].to_numpy().astype(np.float32)
    exact_params=WIDTH*(dense.shape[1]+2)+1+EMBED*(WIDTH+1+vocab)
    dense_width=round((exact_params-1)/(dense.shape[1]+2))
    eval_scores={}
    records={}
    for name,codes in zip(ARMS,(leaves,placebo,None)):
        torch.manual_seed(SEED)
        model=Head(dense.shape[1],vocab,WIDTH if codes is not None else dense_width,codes is not None)
        records[name]=fit(model,dense,y,use,starts,counts,logits,codes)
        eval_scores[name]=predict(model.eval(),dense,logits,codes,held)
        print(json.dumps(dict(stage=name,**records[name])),flush=True)
    rows,result=evaluate(truth,meta,~train,counts,anchor,eval_scores)
    rows.write_parquet(output/'held-scores.parquet',compression='zstd')
    report=dict(protocol_sha256=digest(HERE/'protocol.json'),tree_p_sha256=digest(MODEL),r02_p_sha256=digest(ANCHOR),
                dense_width=int(dense_width),preflight=debug,training=records,validation=result,
                held_scores_sha256=digest(output/'held-scores.parquet'),elapsed_s=time.monotonic()-started)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(stage='completed',elapsed_s=report['elapsed_s'])),flush=True)


if __name__=='__main__':
    main()
