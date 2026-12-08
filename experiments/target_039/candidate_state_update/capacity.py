"""Measure how well earlier candidates can explain known later user updates."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment, nnls

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'capacity-protocol.json'
PUBLISHED = HERE.parent / 'retrieval/action_coverage/results.json'
HISTORY = ['history__item_id','history__event_type','history__event_source']
CAND_IDX = 'item_id__embedding_idx'
FLOATS = [f'f{i}' for i in range(1,6)]
MID = int(datetime(2026,9,13,tzinfo=timezone.utc).timestamp())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(x):
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>1e-8)


def tangent(x,u):
    return x - (x @ u)[...,None] * u


def known_prefix(previous, later):
    old = list(zip(*(previous[name] for name in HISTORY)))
    updated = list(zip(*(later[name] for name in HISTORY)))
    if len(old) < 8 or len({item for item,_,_ in old[:8] if item>0})<3:
        return None
    where = [i for i in range(len(updated)-7) if updated[i:i+8]==old[:8]]
    if len(where) != 1:
        return None
    return {item for item,_,_ in updated[:where[0]] if item>0}-{item for item,_,_ in old}


def load_source(inventory_path, roster_path):
    registry = json.loads(inventory_path.read_text())
    if len(registry) != 62:
        raise ValueError('The frozen capacity audit requires the original 62-shard inventory')
    roster = pl.read_parquet(roster_path)
    eligible = roster.filter((pl.col('prior_ts')>=MID)|(pl.col('later_ts')<MID))
    one_user = (eligible.sort('prior_ts','prior_feed','later_feed')
                .unique('user_id',keep='first',maintain_order=True))
    requested = np.unique(np.r_[one_user['prior_feed'].to_numpy(), one_user['later_feed'].to_numpy()]).tolist()
    cols = ['feed_id','user_id','timestamp','user_embedding','item_id','pos','category_id','target',*FLOATS,CAND_IDX,*HISTORY]
    frames = [
        pl.scan_parquet(info['path']).filter(pl.col('feed_id').is_in(requested)).select(*cols).collect()
        for info in registry.values()
    ]
    raw = pl.concat(frames)
    if len(raw) != len(requested) or raw['feed_id'].n_unique() != len(requested):
        raise ValueError('Source snapshots lost official keys')
    if raw['user_embedding'].list.len().min()!=128 or raw['user_embedding'].list.len().max()!=128:
        raise ValueError('The official user vectors must have width 128')
    coverage = {'verified_local_shards':len(registry),'original_adjacent_pairs_within_24h':len(roster),
                'pairs_in_one_calendar_half':len(eligible),'one_earliest_pair_per_user':len(one_user)}
    return one_user, {row['feed_id']:row for row in raw.iter_rows(named=True)}, coverage


def candidate_inputs(row,u,storage):
    items = np.asarray(row['item_id'])
    label = np.asarray(row['target'])
    index = np.asarray(row[CAND_IDX])
    pos = np.asarray(row['pos'])
    category = np.asarray(row['category_id'])
    f = np.column_stack([row[name] for name in FLOATS])
    if (not (len(items)==len(label)==len(index)==len(pos)==len(category)==len(f))
            or not np.isin(label,[0,1]).all() or not np.any(label==1)
            or not np.isfinite(f).all() or len(set(pos))!=len(pos) or np.any(pos<0)
            or np.any((index< -1)|(index>=len(storage)))):
        raise ValueError(f'Invalid official candidate labels or rows for {row["feed_id"]}')
    raw = np.zeros((len(index),128), dtype=np.float64)
    raw[index>=0] = storage[index[index>=0]]
    original = unit(raw)
    scores = original @ u
    projected = unit(tangent(original,u))
    valid = (items>0) & (np.linalg.norm(projected,axis=1)>0)
    positive = (label==1) & valid
    negative = (label==0) & valid & ~np.isin(items,items[label==1])
    active, control = np.flatnonzero(positive), np.flatnonzero(negative)
    # A one-to-one assignment keeps all arms on the same number of candidates.
    if len(active) and len(control):
        diff_pos = abs(pos[active,None]-pos[None,control])
        diff_cos = abs(scores[active,None]-scores[None,control])
        same_cat = category[active,None]==category[None,control]
        scaled = (f-f.mean(axis=0))/f.std(axis=0).clip(1e-6)
        costs = (diff_pos/12)**2+(diff_cos/.05)**2+np.mean((scaled[active,None]-scaled[None,control])**2,axis=-1)
        allowed = same_cat & (diff_pos<=12) & (diff_cos<=.05)
        pp,nn = linear_sum_assignment(np.where(allowed,costs,1e6))
        keep = allowed[pp,nn]
        match_p,match_n = active[pp[keep]],control[nn[keep]]
    else:
        match_p,match_n = np.empty(0,dtype=int),np.empty(0,dtype=int)
    return projected[active], projected[match_p], projected[match_n], items[label == 1], items[label == 0]


def oracle(pool,y):
    if not len(pool):
        return [None,None,None]
    uniform = unit(pool.sum(0)) @ y
    best = (pool @ y).max()
    weight,_ = nnls(pool.T, y, maxiter=max(30,10*len(pool)))
    forecast = pool.T @ weight
    result = unit(forecast) @ y
    if result < max(0,best) - 1e-8 or result>1+1e-8:
        raise ValueError('Cone optimum contradicts single-ray or unit norm bound')
    return [float(uniform),float(best),float(result)]


def bootstrap(vals):
    a=np.asarray(vals,dtype=float)
    if len(a)==0:
        return None
    rng=np.random.default_rng(20261117)
    means=a[rng.integers(len(a),size=(5000,len(a)))].mean(axis=1)
    return {'mean':float(a.mean()),'ci95':np.quantile(means,[.025,.975]).tolist(),'users':len(a)}


def read_examples(inventory_path, roster_path, embeddings):
    scope, raw, counts = load_source(inventory_path, roster_path)
    info = json.loads((embeddings / 'data.meta').read_text())
    vecs = np.memmap(embeddings / 'data.memmap', mode='r', dtype=info['dtype'],
                    shape=tuple(info['shape']), order=info['order'])
    examples=[]
    for m in scope.iter_rows(named=True):
        a,b=raw[m['prior_feed']],raw[m['later_feed']]
        if not (a['user_id']==b['user_id']==m['user_id'] and a['timestamp']==m['prior_ts']<b['timestamp']==m['later_ts']):
            raise ValueError('An official longitudinal pair changed')
        elapsed=b['timestamp']-a['timestamp']
        if elapsed>86400 or min(a['timestamp'],b['timestamp'])<MID<=max(a['timestamp'],b['timestamp']):
            raise ValueError('Snapshot lies outside fixed gap or temporal evaluation')
        u,v=(unit(np.asarray(x['user_embedding'],dtype=np.float64)) for x in [a,b])
        delta=tangent(v,u)
        change=np.linalg.norm(delta)
        p,pm,nm,p_ids,n_ids=candidate_inputs(a,u,vecs)
        prefix=known_prefix(a,b)
        entry={
            'wave':'early' if b['timestamp']<MID else 'late','elapsed':elapsed,'user':m['user_id'],
            'old_u':u,'shift':change,'nonzero_state':bool(u.any() and v.any() and change>1e-6),
            'actual':unit(delta),'positive':p,'matched_positive':pm,'matched_negative':nm,
            'prefix':prefix is not None,
            'observed_original_positives_in_prefix':0 if prefix is None else len(set(p_ids)&prefix),
            'observed_original_negatives_in_prefix':0 if prefix is None else len(set(n_ids)&prefix),
            'positive_id_count':len(set(p_ids)),
            'negative_id_count':len(set(n_ids)),
        }
        examples.append(entry)
    return examples,counts


def donors(examples):
    groups={}
    rng=np.random.default_rng(666)
    for i,entry in enumerate(examples):
        if entry['nonzero_state'] and len(entry['matched_positive']):
            key=entry['wave'],np.searchsorted([3600,21600],entry['elapsed']),np.searchsorted([.12,.28,.45],entry['shift'])
            groups.setdefault(key,[]).append(i)
    result={}
    for indices in groups.values():
        if len(indices)>1:
            order=rng.permutation(indices)
            result.update(zip(order,np.roll(order,1)))
    return result


def measure(examples):
    placebo_indices=donors(examples)
    for i,entry in enumerate(examples):
        entry['full_positive'] = oracle(entry['positive'],entry['actual']) if entry['nonzero_state'] else [None]*3
        if i not in placebo_indices:
            continue
        other=examples[placebo_indices[i]]
        if entry['user']==other['user']:
            raise ValueError('The shuffled state must come from a different user')
        random_target=unit(tangent(other['actual'],entry['old_u']))
        entry['matched_pos_actual']=oracle(entry['matched_positive'],entry['actual'])
        entry['matched_neg_actual']=oracle(entry['matched_negative'],entry['actual'])
        entry['matched_pos_placebo']=oracle(entry['matched_positive'],random_target)
    return examples


def summarize(scope):
    anchored=[x for x in scope if x['prefix']]
    nonzero=[x for x in scope if x['nonzero_state']]
    covered=[x for x in nonzero if x['full_positive'][2] is not None]
    matched=[x for x in nonzero if 'matched_pos_actual' in x]
    multi=[x for x in matched if len(x['matched_positive'])>=2]
    positive_count=sum(x['positive_id_count'] for x in anchored)
    negative_count=sum(x['negative_id_count'] for x in anchored)
    recovered_pos=sum(x['observed_original_positives_in_prefix'] for x in anchored)
    recovered_neg=sum(x['observed_original_negatives_in_prefix'] for x in anchored)
    def average(samples,key):
        return None if not samples else np.mean([x[key] for x in samples],axis=0).tolist()
    return {
        'all_users':len(scope),'state_nonzero_changed':len(nonzero),'with_positive_vector':len(covered),
        'with_matched_negative':len(matched),'matched_multiple_positive':len(multi),
        'matched_positive_rows':sum(len(x['matched_positive']) for x in matched),
        'history_anchor_users':len(anchored), 'positives_at_anchor':positive_count,'negatives_at_anchor':negative_count,
        'positive_ids_recovered':recovered_pos,'negative_ids_recovered':recovered_neg,
        'positive_recovery':None if positive_count==0 else recovered_pos/positive_count,
        'negative_recovery':None if negative_count==0 else recovered_neg/negative_count,
        'full_positive_mean_uniform_single_cone':average(covered,'full_positive'),
        'matched_positive_mean_uniform_single_cone':average(matched,'matched_pos_actual'),
        'matched_negative_mean_uniform_single_cone':average(matched,'matched_neg_actual'),
        'matched_shuffled_mean_uniform_single_cone':average(matched,'matched_pos_placebo'),
        'paired_positive_vs_negative_cone':bootstrap([x['matched_pos_actual'][2]-x['matched_neg_actual'][2] for x in matched]),
        'paired_true_vs_shuffled_cone':bootstrap([x['matched_pos_actual'][2]-x['matched_pos_placebo'][2] for x in matched]),
        'paired_cone_vs_best_positive_ray_multi':bootstrap([x['matched_pos_actual'][2]-max(0,x['matched_pos_actual'][1]) for x in multi]),
        'paired_cone_vs_uniform_multi':bootstrap([x['matched_pos_actual'][2]-x['matched_pos_actual'][0] for x in multi]),
    }


def full_receipt(receipt_path):
    payload = receipt_path.read_bytes()
    if payload != PUBLISHED.read_bytes():
        raise ValueError('Existing local full-train receipt differs from published repository artifact')
    full = json.loads(payload)
    if full['source']['parts']!=512 or full['source']['unique_feed_ids']!=3151208:
        raise ValueError('Not the completed all-shard history coverage audit')
    d=full['within_1h']
    return {'sha256':hashlib.sha256(payload).hexdigest(), 'parts':full['source']['parts'],
            'complete_feeds':full['source']['unique_feed_ids'],
            'unambiguous_pairs':d['both_endpoints_unambiguous_pairs'],'distinct_users_with_unambiguous_pair':d['distinct_users_with_pair'],
            'anchored_pairs':d['anchored_pairs'],'distinct_anchored_users':d['distinct_anchored_users'],
            'nonempty_prefix_pairs':d['nonempty_prefix_pairs'],
            'scope':'Source proof for chronology and recovered history only. The full audit did not examine user-vector changes.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True, help='CRC-verified JSON inventory of original shards')
    parser.add_argument('--roster', type=Path, required=True, help='The prior 1d-members Parquet from user_state_transition')
    parser.add_argument('--item-embeddings', type=Path, required=True, help='Official production data.meta and data.memmap directory')
    parser.add_argument('--full-receipt', type=Path, default=PUBLISHED, help='Optional mirror of the checked 512-shard history audit')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    examples,metadata=read_examples(args.inventory, args.roster, args.item_embeddings)
    measure(examples)
    windows={'1h':(0,3600),'1_6h':(3600,21600),'6_24h':(21600,86400),'all':(0,86400)}
    result={'protocol_sha256':digest(PROTOCOL), 'roster_sha256':digest(args.roster),
            'inventory_sha256':digest(args.inventory), 'extraction':metadata,
            'existing_full_shard_evidence':full_receipt(args.full_receipt), 'assessment':{}}
    for wave in ['early','late','combined']:
        result['assessment'][wave]={
            name:summarize([e for e in examples if (wave=='combined' or e['wave']==wave) and lo<e['elapsed']<=hi])
            for name,(lo,hi) in windows.items()
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__=='__main__':
    main()
