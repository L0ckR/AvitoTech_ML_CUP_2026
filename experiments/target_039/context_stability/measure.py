"""Measure r02 sensitivity to masking weak candidates in a fixed slate."""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from experiments.neural_fulltrain_20261117.compare import (
    KEYS, digest, independent_ensemble, ordinal, paired_bootstrap, per_feed_ndcg,
)
from experiments.target_039.induced_ranker.measure import FIT_END, TUNE_END, ANCHOR, FEATURES, SID, VAL, collate, load_data
from neural_model import HistoryRanker

CODE = Path(__file__).resolve().parent
ARCHIVE = Path('/tmp/avito-fulltrain/results/train-r02')
STOCK, VIEW_A, VIEW_B, AVG = ('stock', 'view_a', 'view_b', 'avg_views')


def scores(model, data, evaluation):
    sizes, hist = np.diff(data.offsets)[evaluation], np.diff(data.history_offsets)[evaluation]
    order = evaluation[np.lexsort((hist, sizes, hist//32))]
    arrays = {name: np.full(len(data.keys), np.nan, dtype=np.float32) for name in (STOCK, VIEW_A, VIEW_B, AVG)}
    hash_values = data.keys.select(pl.struct(KEYS).hash(seed=666)).to_series().to_numpy()
    identifiers = data.keys['item_id'].to_numpy()
    with torch.inference_mode():
        for start in range(0, len(order), 32):
            batch_ids = order[start:start+32]
            batch = collate(data, batch_ids)
            full = model(batch).numpy()
            pad = batch['candidate_padding'].numpy()
            masks = np.zeros_like(pad)
            eligible = np.zeros_like(pad)
            for j, i in enumerate(batch_ids):
                a, b = data.offsets[i:i+2]
                n = b-a
                priority = np.lexsort((identifiers[a:b], -full[j,:n]))
                bound = max(10,(n+3)//4)
                eligible[j, priority[:bound]] = True
                tail = priority[bound:]
                hashed = tail[np.lexsort((identifiers[a:b][tail], hash_values[a:b][tail]))]
                masks[j, hashed[::2]] = True
            tails = ~pad & ~eligible
            complement = tails & ~masks
            if not np.array_equal(complement | masks, tails):
                raise AssertionError('Complementary mask construction failed')
            a_score, b_score = [
                model({**batch, 'candidate_padding':torch.as_tensor(pad | masked)}).numpy()
                for masked in (masks, complement)
            ]
            for j, i in enumerate(batch_ids):
                a, b = data.offsets[i:i+2]
                n = b-a
                x = full[j,:n]
                rows = np.arange(a,b)
                top = eligible[j,:n]
                arrays[STOCK][rows] = x
                sa, sb = a_score[j,:n], b_score[j,:n]
                for name, z in ((VIEW_A, sa), (VIEW_B, sb), (AVG, .5*(sa+sb))):
                    # Every reassigned top row remains strictly above any tail;
                    # use ordinals directly to bypass scale/tie artifacts.
                    frozen = np.lexsort((identifiers[rows][~top], -x[~top]))
                    updated = np.lexsort((identifiers[rows][top], -z[top]))
                    target_order = np.r_[np.flatnonzero(top)[updated], np.flatnonzero(~top)[frozen]]
                    arrays[name][rows[target_order]] = np.arange(n,0,-1)
            if start % 2048 == 0:
                print(json.dumps({'feeds':int(start+len(batch_ids))}),flush=True)
    columns = [pl.Series(name, arr) for name,arr in arrays.items()]
    predicted = data.keys.with_columns(*columns,pl.Series('target', data.targets.numpy(),dtype=pl.Int8))
    return predicted.filter(pl.col(STOCK).is_finite()).sort(KEYS)


def target_at_first(rank, counts, y):
    return y[rank == np.repeat(counts, counts)]


def evaluate(data, frame):
    paths = [ARCHIVE/f'seed-{seed}'/'validation_predictions.parquet' for seed in (666,42,2026)]
    archives = [pl.read_parquet(path).sort(KEYS) for path in paths]
    original = pl.read_parquet(ARCHIVE/'ensemble-validation.parquet').sort(KEYS)
    fields = [*KEYS,'target']
    for f in [original,*archives]:
        if not f.select(fields).equals(frame.select(fields)):
            raise AssertionError('The exact candidate keys and labels must match the baseline.')
    feed,item,y = (frame[x].to_numpy() for x in fields)
    ids, counts = np.unique(feed, return_counts=True)
    meta = data.feeds.filter(pl.col('timestamp') > FIT_END).sort('feed_id')
    np.testing.assert_array_equal(meta['feed_id'],ids)
    baseline = ordinal(feed,item,original['score'].to_numpy())
    np.testing.assert_array_equal(baseline,independent_ensemble(archives))
    sid = pl.read_parquet(SID).sort('feed_id')
    np.testing.assert_array_equal(sid['feed_id'],ids)
    np.testing.assert_allclose(sid['r02'],per_feed_ndcg(feed,y,baseline)[1],rtol=0,atol=1e-12)
    gate = (51 <= counts) & (counts <= 119)
    ranks = {name:ordinal(feed,item,frame[name].to_numpy()) for name in (STOCK,VIEW_A,VIEW_B,AVG)}
    archived_stock = ordinal(feed,item,archives[0]['score'].to_numpy())
    stable = sum(ordinal(feed,item,frame['score'].to_numpy()) for frame in archives[1:])
    ensemble_stock = ordinal(feed,item,stable+ranks[STOCK])
    ensemble_view = ordinal(feed,item,stable+ranks[AVG])
    scores = {name:per_feed_ndcg(feed,y,r)[1] for name,r in ranks.items()}
    scores.update({
        'archive':per_feed_ndcg(feed,y,baseline)[1],
        'archive_seed666':per_feed_ndcg(feed,y,archived_stock)[1],
        'replacement_stock':per_feed_ndcg(feed,y,ensemble_stock)[1],
        'replacement_masked':per_feed_ndcg(feed,y,ensemble_view)[1],
    })
    scores['incumbent'] = np.where(gate,sid['deployment_behavioral'],scores['archive'])
    for stem in ('stock','masked'):
        scores['sid_preserve_'+stem] = np.where(gate,scores['incumbent'],scores['replacement_'+stem])
    users=meta['user_id'].to_numpy()
    groups=np.where(users>0,users,-ids.astype(np.int64)-1)
    winners = {name:item[r == np.repeat(counts, counts)] for name,r in ranks.items()}
    first = {name:target_at_first(r,counts,y) for name,r in ranks.items()}
    stock1 = first[STOCK]>0
    avg1 = first[AVG]>0
    best = np.maximum.reduce([scores[name] for name in (STOCK,VIEW_A,VIEW_B)])
    results={}
    is_early = meta['timestamp'].to_numpy() <= TUNE_END
    for split, g in [('early', is_early), ('late', ~is_early)]:
        changed = winners[STOCK] != winners[AVG]
        results[split] = {
            'feeds':int(g.sum()), 'ndcg':{k:float(v[g].mean()) for k,v in scores.items()},
            'paired': {
                f'{a}_vs_{b}':paired_bootstrap((scores[a]-scores[b])[g],groups[g])
                for a,b in [(VIEW_A,STOCK),(VIEW_B,STOCK),(AVG,STOCK),(STOCK,'archive_seed666'),
                            ('replacement_masked','replacement_stock'),
                            ('sid_preserve_masked','sid_preserve_stock'),('sid_preserve_masked','incumbent')]
            },
            'top1_changed': int((g & changed).sum()),
            'top1_improved': int((g & ~stock1 & avg1).sum()),
            'top1_degraded': int((g & stock1 & ~avg1).sum()),
            'top1_disagreement_two_views':int((g & (winners[VIEW_A] != winners[VIEW_B])).sum()),
            'top1_oracle_recoverable_of_stock_errors': int((g & ~stock1 & ((first[VIEW_A] > 0) | (first[VIEW_B] > 0))).sum()),
            'stock_top1_errors':int((g & ~stock1).sum()),
            'oracle_any_actual_view_ndcg_delta':float((best-scores[STOCK])[g].mean()),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=range(1,7), default=6)
    parser.add_argument('--replay', action='store_true', help='Recalculate all metrics from a completed output directory')
    args = parser.parse_args()
    if args.replay:
        replay(args.output)
        return
    started = time.monotonic()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    checkpoint_path=ANCHOR.with_name('model.pt')
    config=torch.load(checkpoint_path, weights_only=True, map_location='cpu')
    model=HistoryRanker(**config['model_params']).eval()
    model.load_state_dict(config['state_dict'],strict=True)
    data=load_data(VAL,FEATURES,config)
    if data.positions is not None:
        raise ValueError('Only official randomized validation can be evaluated')
    chosen=np.flatnonzero(data.feeds['timestamp'].to_numpy() > FIT_END)
    if len(chosen)!=6880:
        raise ValueError('Fixed validation split expected')
    frame=scores(model,data,chosen)
    if frame.height != 662210 or frame.select(pl.struct(KEYS).n_unique()).item()!=662210:
        raise ValueError('Expected fixed original keys')
    frame.write_parquet(args.output/'scores.parquet')
    result={'splits':evaluate(data,frame),'elapsed_s':time.monotonic()-started,
            'checkpoint_sha256':digest(checkpoint_path),'protocol_sha256':digest(CODE/'protocol.json'),
            'scores_sha256':digest(args.output/'scores.parquet')}
    (args.output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result),flush=True)


def replay(output):
    observed = json.loads((output/'report.json').read_text())
    raw_scores = output/'scores.parquet'
    if observed['scores_sha256'] != digest(raw_scores) or observed['protocol_sha256'] != digest(CODE/'protocol.json'):
        raise ValueError('Expected the original scores and protocol from the completed run')
    frame = pl.read_parquet(raw_scores)
    raw = pl.scan_parquet(sorted((VAL/'impressions').glob('*.parquet')))
    truth = (raw.filter(pl.col('timestamp') > FIT_END).select(*KEYS,'target')
             .explode('item_id','target').sort(KEYS).collect())
    if not truth.equals(frame.select(*KEYS,'target')):
        raise ValueError('Archived scores do not reproduce the raw official keys and targets')
    data = SimpleNamespace(feeds=raw.select('feed_id','user_id','timestamp').collect())
    if observed['splits'] != evaluate(data,frame):
        raise AssertionError('Original metrics and intervals did not reproduce')
    print(f'Reproduced all metrics and intervals on {truth.height:,} exact official candidate rows.')


if __name__ == '__main__':
    main()
