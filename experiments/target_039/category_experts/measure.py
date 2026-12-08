"""Compare category-specific frozen r02 readouts to matched shared controls."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch
from torch import nn
from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = Path('/tmp/avito-observation-neural-039')
PRODUCTION = Path('/tmp/avito-ml-cup-2026/neural-raw/train/impressions')
VALIDATION = Path('/tmp/avito-model-plan/real_val/impressions')
ARCHIVE = Path('/tmp/avito-fulltrain/results/train-r02')
SID = ROOT/'solution/sid-next-item-20261118/per_feed.parquet'
FIT_END,TUNE_END = 1790110848,1790233728
KEYS = ('feed_id','item_id')
SEED, BATCH, CATEGORY_COUNT = 666, 64, 54
ARMS = ('category','shuffled','shared')


def extract(cache, key, paths, is_p):
    raw = pl.scan_parquet(paths)
    target = raw.select(*KEYS,'category_id','target', *(['pos'] if is_p else []))
    unfold = (*KEYS,'pos') if is_p else KEYS
    candidate = (*unfold,'target')
    data = pl.read_parquet(cache/f'{key}.parquet').with_row_index('h_idx')
    compare_keys = [pl.col(k).cast(pl.Int64) for k in unfold]
    target = (target.filter(pl.col('feed_id').is_in(data['feed_id'].unique().implode()))
              .explode([k for k in target.collect_schema().names() if k != 'feed_id'])
              .with_columns(*compare_keys).collect())
    ordered = data.with_columns(*compare_keys).sort(unfold)
    joined = ordered.join(target.select(*candidate,'category_id'),on=candidate,how='left',validate='1:1',maintain_order='left')
    if joined['category_id'].null_count() or len(target)!=len(data) or not joined['target'].is_in([0,1]).all():
        raise ValueError(f'Saved states do not have exact official labels and keys: {key}')
    hidden = np.load(cache/f'{key}.npy',mmap_mode='r')
    if hidden.shape!=(len(data),128) or hidden.dtype!=np.float32:
        raise ValueError(f'Missing full-width frozen candidate states: {key}')
    return joined,hidden


class Packed:
    def __init__(self, frame, hidden, offsets=None, bias=None):
        self.frame = frame
        self.hidden=hidden
        self.source = frame['h_idx'].to_numpy()
        self.ids, self.starts, self.counts=np.unique(frame['feed_id'],return_index=True,return_counts=True)
        self.ends=self.starts+self.counts
        self.category=frame['category_id'].to_numpy().astype(np.int64)
        if self.category.min()<0 or self.category.max()>=CATEGORY_COUNT:
            raise ValueError('Unexpected actual category code')
        self.target=frame['target'].to_numpy().astype(np.float32)
        if (np.add.reduceat(self.target,self.starts)<=0).any():
            raise ValueError('All observed slates should have a positive here')
        self.stock=frame['raw'].to_numpy().astype(np.float32)
        self.logits = self.stock.copy()
        if offsets is not None:
            self.logits+=bias[np.searchsorted(offsets,frame['pos'].to_numpy(),side='left')]
        self.shuffled=self.category.copy()
        key=(*KEYS,'pos') if offsets is not None else KEYS
        hashed=frame.select(pl.struct(key).hash(seed=SEED)).to_series().to_numpy()
        for a,b in zip(self.starts,self.ends):
            permutation = np.argsort(hashed[a:b],kind='stable')
            self.shuffled[a+permutation] = np.sort(self.category[a:b])
        self.differs=self.category!=self.shuffled

    def batch(self, indices, mean, sd):
        rows=np.concatenate([np.arange(self.starts[i],self.ends[i]) for i in indices])
        h = ((self.hidden[self.source[rows]]-mean)/sd).clip(-10,10)
        size=self.counts[indices]
        group=np.repeat(np.arange(len(indices)),size)
        values=tuple(torch.from_numpy(x) for x in
                     (h,self.category[rows],self.shuffled[rows],self.logits[rows],self.target[rows],group))
        return rows, values

    def selected_groups(self, mask):
        row_mask = np.repeat(mask,self.counts)
        return self.frame.filter(pl.Series(row_mask))

    def route_summary(self):
        return {'feeds':len(self.ids),'rows':len(self.frame),'categories':len(np.unique(self.category)),
                'rows_with_shuffled_route_changed':int(self.differs.sum()),
                'positive_rows_with_shuffled_route_changed':int(((self.target==1)&self.differs).sum())}


class Head(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm=arm
        width = 23 if arm=='shared' else 16
        self.projection=nn.Linear(128,width)
        self.output=nn.Linear(width,1,bias=False)
        self.intercept=nn.Embedding(CATEGORY_COUNT,1)
        self.routes=None if arm=='shared' else nn.Embedding(CATEGORY_COUNT,width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.intercept.weight)
        if self.routes is not None:
            nn.init.zeros_(self.routes.weight)

    def forward(self,x,category,shuffled,anchor):
        representation=torch.nn.functional.gelu(self.projection(x))
        score=self.output(representation).squeeze(-1)+self.intercept(category).squeeze(-1)
        if self.routes is not None:
            route=category if self.arm=='category' else shuffled
            score=score+(self.routes(route)*representation).sum(-1)
        return score+anchor


def group_loss(prediction,target,group,counts):
    peak=prediction.new_full((counts,),-torch.inf)
    peak.scatter_reduce_(0,group,prediction.detach(),reduce='amax',include_self=True)
    local=prediction-peak[group]
    denom=prediction.new_zeros(counts).scatter_add_(0,group,local.exp())
    n=prediction.new_zeros(counts).scatter_add_(0,group,target)
    selected=prediction.new_zeros(counts).scatter_add_(0,group,local*target)
    return denom.log()-selected/n


def schedule(indices,epochs):
    rng=np.random.default_rng(SEED)
    result=[]
    for _ in range(epochs):
        order=rng.permutation(indices)
        result.extend(order[i:i+BATCH] for i in range(0,len(order),BATCH))
    return result


def train(arms, inputs, order, mean, sd, lr):
    records={}
    for name, model in arms.items():
        model.train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
        losses=[]
        for indices in order:
            _,(x,actual,shuffle,anch,y,g)=inputs.batch(indices,mean,sd)
            optimizer.zero_grad(set_to_none=True)
            score=model(x,actual,shuffle,anch)
            loss=group_loss(score,y,g,len(indices)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        records[name]={'applied_optimizer_steps':len(losses),'mean_training_listnet':float(np.mean(losses))}
    return records


@torch.inference_mode()
def infer(arms,data,indices,mean,sd):
    arrays={name:np.full(len(data.frame),np.nan,dtype=np.float32) for name in arms}
    losses={name:np.full(len(data.ids),np.nan,dtype=np.float32) for name in (*arms,'frozen')}
    for start in range(0,len(indices),BATCH):
        batch_ids=indices[start:start+BATCH]
        rows,(x,actual,shuffle,anch,y,g)=data.batch(batch_ids,mean,sd)
        losses['frozen'][batch_ids]=group_loss(anch,y,g,len(batch_ids)).numpy()
        for name,model in arms.items():
            model.eval()
            score=model(x,actual,shuffle,anch)
            arrays[name][rows]=score.numpy()
            losses[name][batch_ids]=group_loss(score,y,g,len(batch_ids)).numpy()
    return arrays,losses


def read_inputs(cache):
    info=json.loads((cache/'manifest.json').read_text())
    anchor=ARCHIVE/'seed-666/pretrained.pt'
    if info['anchor_sha256']!=digest(anchor):
        raise ValueError('Hidden states come from a different checkpoint')
    state=torch.load(anchor,weights_only=True,map_location='cpu')
    original=state['state_dict']
    trace=json.loads(anchor.with_name('run.json').read_text())['pretraining']
    blocks=[]
    caches=[]
    offset=0
    for i in range(4):
        key=f'production-{i}'
        frame,hidden=extract(cache,key,[PRODUCTION/info[key]['part']],True)
        if frame['feed_id'].n_unique()!=768 or frame.height!=info[key]['candidates']:
            raise ValueError('Production sample no longer matches its cache manifest')
        blocks.append(frame.with_columns(pl.col('h_idx')+offset))
        caches.append(hidden)
        offset+=len(hidden)
    p=Packed(pl.concat(blocks).sort(*KEYS,'pos'),np.concatenate(caches),
             np.asarray(trace['position_upper_bounds']),np.asarray(trace['position_bias'],dtype=np.float32))
    frame,h=extract(cache,'validation',sorted(VALIDATION.glob('*.parquet')),False)
    r=Packed(frame,h)
    for split in (p,r):
        i=np.linspace(0,len(split.frame)-1,512,dtype=int)
        restored=split.hidden[split.source[i]]@original['head.6.weight'].numpy().ravel()+original['head.6.bias'].numpy()
        np.testing.assert_allclose(restored,split.stock[i],rtol=0,atol=2e-6)
    ts_p = p.frame['timestamp'].to_numpy()[p.starts]
    if p.frame['pos'].min()<0 or ts_p.max()>=r.frame['timestamp'].min():
        raise ValueError('Production must precede randomized fit')
    held_p=np.flatnonzero(p.frame['holdout'].to_numpy()[p.starts])
    train_p=np.flatnonzero(~np.isin(np.arange(len(p.ids)),held_p))
    ts_r=r.frame['timestamp'].to_numpy()[r.starts]
    train_r=np.flatnonzero(ts_r<=FIT_END)
    held_r=np.flatnonzero(ts_r>FIT_END)
    if tuple(map(len,[train_p,held_p,train_r,held_r]))!=(2304,768,7543,6880):
        raise ValueError('The exact fixed fit/held sizes are required')
    sample=p.hidden[p.source[np.repeat(np.isin(np.arange(len(p.ids)),train_p),p.counts)]]
    mean=sample.mean(axis=0,dtype=np.float64).astype(np.float32)
    sd=sample.std(axis=0,dtype=np.float64).astype(np.float32).clip(1e-6)
    return p,r,train_p,held_p,train_r,held_r,mean,sd


def assess(data,held,raw,score_path):
    mask=np.isfinite(raw['category'])
    f=data.frame.filter(pl.Series(mask))
    feed,item,y=(f[k].to_numpy() for k in (*KEYS,'target'))
    reference=pl.read_parquet(ARCHIVE/'ensemble-validation.parquet').sort(KEYS).with_columns(pl.col(*KEYS).cast(pl.Int64))
    if len(f)!=662210 or not f.select(*KEYS,'target').equals(reference.select(*KEYS,'target')):
        raise ValueError('Every held row must be the same as released r02')
    sid=pl.read_parquet(SID).sort('feed_id')
    ids,size=np.unique(feed,return_counts=True)
    np.testing.assert_array_equal(ids,sid['feed_id'])
    meta=data.frame[data.starts[held]]
    np.testing.assert_array_equal(ids,meta['feed_id'])
    r02=ordinal(feed,item,reference['score'].to_numpy())
    metrics={'frozen':per_feed_ndcg(feed,y,ordinal(feed,item,data.stock[mask]))[1],
             'r02':per_feed_ndcg(feed,y,r02)[1]}
    gate=(51<=size)&(size<=119)
    np.testing.assert_allclose(metrics['r02'],sid['r02'],rtol=0,atol=1e-12)
    metrics['incumbent']=np.where(gate,sid['deployment_behavioral'],metrics['r02'])
    for name,array in raw.items():
        rank=ordinal(feed,item,array[mask])
        metrics[name]=per_feed_ndcg(feed,y,rank)[1]
        blend=per_feed_ndcg(feed,y,ordinal(feed,item,3*r02+rank))[1]
        metrics[f'sid_{name}']=np.where(gate,metrics['incumbent'],blend)
    user=meta['user_id'].to_numpy()
    groups=np.where(user>0,user,-ids-1)
    early=meta['timestamp'].to_numpy()<=TUNE_END
    pairs=[('category','shuffled'),('category','shared'),('category','frozen'),('category','r02'),
           ('sid_category','incumbent'),('sid_category','sid_shuffled'),('sid_category','sid_shared')]
    out={}
    for split,g in [('early',early),('late',~early)]:
        out[split]={'feeds':int(g.sum()),'ndcg':{k:float(v[g].mean()) for k,v in metrics.items()},
                    'paired':{f'{a}_vs_{b}':paired_bootstrap((metrics[a]-metrics[b])[g],groups[g]) for a,b in pairs}}
    f.select(*KEYS,'target').with_columns(*(pl.Series(k,v[mask]) for k,v in raw.items())).write_parquet(score_path)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=CACHE, help='Pinned frozen observation-model representations')
    parser.add_argument('--threads', type=int, choices=range(1, 8), default=3)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    score_path = args.output_dir / 'held-scores.parquet'
    started=time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    p,r,fit_p,held_p,fit_r,held_r,mean,sd=read_inputs(args.cache)
    arms={}
    for name in ARMS:
        torch.manual_seed(SEED)
        arms[name]=Head(name)
    if any(not torch.equal(x,y) for x,y in zip(arms['category'].state_dict().values(),arms['shuffled'].state_dict().values())):
        raise ValueError('Matched routing arms must share every initial parameter')
    for name,data,three in [('P',p,fit_p[:3]),('R',r,fit_r[:3])]:
        _,(x,actual,shuffled,anchor,_,_)=data.batch(three,mean,sd)
        for model in arms.values():
            if not torch.equal(model(x,actual,shuffled,anchor).detach(),anchor):
                raise ValueError(f'{name} initial residual must be exactly zero.')
    updates_p=train(arms,p,schedule(fit_p,3),mean,sd,.002)
    _,losses_p=infer(arms,p,held_p,mean,sd)
    user_p=p.frame['user_id'].to_numpy()[p.starts[held_p]]
    cluster_p=np.where(user_p>0,user_p,-p.ids[held_p]-1)
    print(json.dumps(dict(phase='production_complete',elapsed_s=time.monotonic()-started)),flush=True)
    updates_r=train(arms,r,schedule(fit_r,2),mean,sd,.0007)
    raw,losses_r=infer(arms,r,held_r,mean,sd)
    p_comparisons = {}
    for name in ('shuffled','shared','frozen'):
        interval = paired_bootstrap((losses_p['category'] - losses_p[name])[held_p], cluster_p)
        interval['delta_listnet'] = interval.pop('delta_ndcg')
        interval['positive_delta_feeds'] = interval.pop('improved_feeds')
        interval['negative_delta_feeds'] = interval.pop('degraded_feeds')
        p_comparisons[name] = interval
    report={'protocol_sha256':digest(HERE/'protocol.json'),'frozen_cache_manifest_sha256':digest(args.cache/'manifest.json'),
            'parameter_counts':{k:sum(w.numel() for w in h.parameters()) for k,h in arms.items()},
            'P_route_summary':p.route_summary(),'R_route_summary':r.route_summary(),
            'updates_p':updates_p,'updates_r':updates_r,
            'P_held_listnet':{k:float(v[held_p].mean()) for k,v in losses_p.items()},
            'P_held_pair_listnet':p_comparisons,
            'R_held_listnet':{k:float(v[held_r].mean()) for k,v in losses_r.items()},
            'R_validation':assess(r,held_r,raw,score_path),'elapsed_s':time.monotonic()-started,
            'held_scores_sha256':digest(score_path)}
    (args.output_dir/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(phase='completed',elapsed_s=report['elapsed_s'])),flush=True)


if __name__=='__main__':
    main()
