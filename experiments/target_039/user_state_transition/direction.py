import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

parser = argparse.ArgumentParser(description='Measure direction of later production user-vector revisions')
parser.add_argument('--workdir', type=Path, required=True)
args = parser.parse_args()
OUT = args.workdir
INVENTORY=Path('/tmp/avito-hindsight-expanded-039/inventory.json')
MEM=Path('/tmp/avito-ml-cup-2026/neural-raw/train/item_embeddings')
CAND_IDX='item_id__embedding_idx'
HISTORY_IDX='history__item_id__embedding_idx'
F=[f'f{i}' for i in range(1,6)]
SEED=666
meta=json.loads((MEM/'data.meta').read_text())
memory=np.memmap(MEM/'data.memmap',mode='r',dtype=meta['dtype'],shape=tuple(meta['shape']),order=meta['order'])
members=pl.read_parquet(OUT/'1h-members.parquet').filter(pl.col('both_nonzero') & pl.col('embedding_changed'))
early_ids = set(pl.read_parquet(OUT/'1h_early-members.parquet')['prior_feed'].to_list())
parts=[Path(x['path']) for x in json.loads(INVENTORY.read_text()).values()]
feeds=np.unique(np.r_[members['prior_feed'].to_numpy(),members['later_feed'].to_numpy()])
base=['feed_id','user_id','timestamp','user_embedding','item_id','category_id','pos','target',CAND_IDX,HISTORY_IDX,*F]
selected=pl.concat([pl.scan_parquet(p).select(*base).filter(pl.col('feed_id').is_in(feeds.tolist())).collect() for p in parts])
if selected.height!=len(feeds) or selected['feed_id'].n_unique()!=len(feeds):
    raise ValueError('Could not reproduce the exact selected official production feeds')
rows={x['feed_id']:x for x in selected.iter_rows(named=True)}


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)


def vectors(indices):
    ids=np.asarray(indices,dtype=int)
    if not all((ids>=-1)&(ids<len(memory))):
        raise ValueError('Out of range published vector')
    matrix=np.zeros((len(ids),128),dtype=np.float32)
    matrix[ids>=0]=memory[ids[ids>=0]].astype(np.float32)
    return unit(matrix)


def tangent(v,u):
    return v-(v@u)*u


def historical_predictor(v,u,left):
    if len(v)<left+8 or (np.linalg.norm(v[left:left+8],axis=-1)>0).sum()<4:
        return None
    out=tangent(v[left:left+8].mean(axis=0),u)
    return unit(out) if np.linalg.norm(out)>0 else None


def matched_pairs(row,u):
    matrix=vectors(row[CAND_IDX])
    old=matrix @ u
    positions=np.asarray(row['pos'])
    feats=np.stack([row[k] for k in F],axis=-1)
    feats=(feats-feats.mean(axis=0))/np.maximum(feats.std(axis=0),1e-6)
    y=np.asarray(row['target'],dtype=int)
    cats=np.asarray(row['category_id'])
    items=np.asarray(row['item_id'])
    valid=np.linalg.norm(matrix,axis=1)>0
    matched=[]
    for p in np.flatnonzero((y==1)&valid):
        dp=abs(positions-positions[p])
        dc=abs(old-old[p])
        possible=np.flatnonzero((y==0)&valid&(items!=items[p])&(cats==cats[p])&(dp<=12)&(dc<=.05))
        if len(possible)==0:
            continue
        dist=((dp/12)**2+(dc/.05)**2+np.mean((feats-feats[p])**2,axis=1))
        q=possible[np.lexsort((items[possible],dist[possible]))[0]]
        matched.append(matrix[p]-matrix[q])
    return matched


examples=[]
for match in members.iter_rows(named=True):
    first,follow=rows[match['prior_feed']],rows[match['later_feed']]
    if not (first['user_id']==follow['user_id']==match['user_id'] and
            first['timestamp']==match['prior_ts']<follow['timestamp']==match['later_ts']):
        raise ValueError('Snapshot order mismatch')
    prior=unit(np.asarray(first['user_embedding'],dtype=np.float32))
    later=unit(np.asarray(follow['user_embedding'],dtype=np.float32))
    actual=tangent(later,prior)
    if np.linalg.norm(actual)<1e-6:
        continue
    hist=vectors(first[HISTORY_IDX][:40])
    is_early=match['prior_feed'] in early_ids
    examples.append({'wave':'early' if is_early else 'late','true':unit(actual),'length':np.linalg.norm(actual),
                     'user_id':match['user_id'],'anchor':match['has_anchor'],'new_prefix':match['new_prefix'],
                     'elapsed':match['later_ts']-match['prior_ts'], 'pairs': matched_pairs(first,prior),
                     'newest':historical_predictor(hist,prior,0),'older':historical_predictor(hist,prior,32)})


def control_rows(rows):
    assigned={}
    rng=np.random.default_rng(SEED)
    for w in ('early','late'):
        part=[i for i,e in enumerate(rows) if e['wave']==w]
        buckets={}
        for i in part:
            e=rows[i]
            key=(np.searchsorted([900,1800],e['elapsed']),np.searchsorted([.12,.28,.45],e['length']))
            buckets.setdefault(key,[]).append(i)
        for matching in buckets.values():
            if len(matching)>1:
                ordered=rng.permutation(matching)
                assigned.update(zip(ordered,np.roll(ordered,1)))
    if any(rows[a]['user_id']==rows[b]['user_id'] for a,b in assigned.items()):
        raise ValueError('Nonindependent shuffle control')
    return assigned


def paired(values):
    if not values:
        return None
    delta=np.asarray(values,dtype=float)
    rng=np.random.default_rng(20261117)
    bootstrap=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(axis=1)
    return {'mean':float(delta.mean()),'ci95':np.quantile(bootstrap,[.025,.975]).tolist(),'users':len(delta)}


def proportion(values):
    return float(np.mean((values>0).astype(float)+0.5*(values==0)))


per_wave={}
controls=control_rows(examples)
for wave in ('early','late'):
    s={'unfiltered_pairs':int(sum(e['wave']==wave for e in examples))}
    for group in ('all','new_prefix'):
        actual_margins=[]
        placebo_margins=[]
        accuracy_delta=[]
        forecast=[]; older_forecast=[]; forecast_placebo=[]
        compare_delta=[]
        for i,example in enumerate(examples):
            if i not in controls or example['wave']!=wave or (group=='new_prefix' and not example['new_prefix']):
                continue
            placebo=examples[controls[i]]
            matched=example['pairs']
            if matched:
                matrix=np.stack(matched)
                g=matrix @ example['true']
                p=matrix @ placebo['true']
                actual_margins.extend(g)
                placebo_margins.extend(p)
                accuracy_delta.append(proportion(g)-proportion(p))
            if example['newest'] is not None and example['older'] is not None:
                recent=float(example['newest'] @ example['true'])
                older=float(example['older'] @ example['true'])
                shuffled=float(example['newest'] @ placebo['true'])
                forecast.append(recent)
                older_forecast.append(older)
                forecast_placebo.append(shuffled)
                compare_delta.append(recent-older)
        s[group]={'matched_rows':len(actual_margins),
                  'accuracy_true_pair_weighted':proportion(np.array(actual_margins)) if actual_margins else None,
                  'accuracy_placebo_pair_weighted':proportion(np.array(placebo_margins)) if placebo_margins else None,
                  'per_user_paired_accuracy':paired(accuracy_delta),
                  'newest_forecast_mean_cosine':float(np.mean(forecast)) if forecast else None,
                  'oldest_forecast_mean_cosine':float(np.mean(older_forecast)) if forecast else None,
                  'newest_forecast_placebo_mean_cosine':float(np.mean(forecast_placebo)) if forecast else None,
                  'latest_vs_older_cosine':paired(compare_delta)}
    per_wave[wave]=s
(OUT/'direction.json').write_text(json.dumps(per_wave,indent=2,allow_nan=False)+'\n')
print(json.dumps(per_wave,indent=2))
