"""Check the official archive roster and replay raw candidate/history decoding through r02."""
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import torch
from torch.nn.functional import normalize

from neural_data import FeedData
from experiments.target_039.position_permutation.mid_refit.evaluate import reference

LOCAL = Path('/tmp/avito-ml-cup-2026')
SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[3]
R02 = Path('/tmp/avito-fulltrain/results/train-r02')
SPLITS = {'train': LOCAL / 'neural-raw/train', 'val': Path('/tmp/avito-model-plan/real_val'), 'test': LOCAL / 'neural-raw/test'}


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def audit_tensors(name, root, official):
    # Select distributed rows from the first accessible official shard using only feed ID.
    shard = sorted((root / 'impressions').glob('*.parquet'))[0]
    source = pl.read_parquet(shard).sort('feed_id')
    selected = source[np.unique(np.linspace(0, len(source)-1, 48, dtype=int))]
    table = root / 'item_embeddings' if (root / 'item_embeddings').is_dir() else root
    meta = json.loads((table / 'data.meta').read_text())
    matrix = np.memmap(table / 'data.memmap', dtype=meta['dtype'], mode='r', shape=tuple(meta['shape']), order=meta['order'])
    assert matrix.shape[1] == 128 and meta['dtype'] == 'int8'
    with tempfile.TemporaryDirectory() as work:
        fixture = Path(work)
        (fixture / 'impressions').mkdir()
        (fixture / 'item_embeddings').symlink_to(table, target_is_directory=True)
        selected.write_parquet(fixture / 'impressions/part.parquet')
        current = FeedData(fixture, history_limit=256)
        baseline = official.CandidateData(fixture)
        idx = {f:i for i,f in enumerate(current.feeds['feed_id'])}
        pairs = events = missing_events = missing_pairs = 0
        for j, raw in enumerate(selected.iter_rows(named=True)):
            ours = current[idx[raw['feed_id']]]
            base_x, _, base_user, y = baseline[j]
            raw_features = torch.tensor(np.column_stack([raw[f'f{i}'] for i in range(1, 6)]),dtype=torch.float32)
            torch.testing.assert_close(base_x[:,:5],raw_features)
            torch.testing.assert_close(ours['candidate_features'][:,:5],raw_features)
            torch.testing.assert_close(base_x[:,5:133], normalize(ours['candidate_embeddings']))
            torch.testing.assert_close(base_user, normalize(ours['user_embedding'],dim=0))
            torch.testing.assert_close(ours['candidate_category'],torch.tensor(raw['category_id'],dtype=torch.long))
            if name != 'test':
                torch.testing.assert_close(y, ours['target'])
                np.testing.assert_array_equal(raw['target'],ours['target'].numpy())
            for prefix, key in (('history__','history_embeddings'),('','candidate_embeddings')):
                indexes = np.array(raw[prefix+'item_id__embedding_idx'],dtype=int)
                check = np.array(matrix[indexes.clip(0)], copy=True)
                check[indexes<0] = 0
                np.testing.assert_array_equal(check,ours[key].numpy())
                if prefix:
                    events += len(indexes)
                    missing_events += int((indexes<0).sum())
                else:
                    pairs += len(indexes)
                    missing_pairs += int((indexes<0).sum())
            for col,key in (('category_id','category'),('event_type','type'),('event_source','source')):
                np.testing.assert_array_equal(raw['history__'+col],ours['history_'+key].numpy())
        return dict(shard=shard.name,feeds=len(selected),candidates=pairs,history_events=events,
                    missing_candidate_emb=missing_pairs,missing_event_emb=missing_events)


def main():
    with ZipFile(LOCAL/'competition-index.zip') as archive:
        names = archive.namelist()
        totals = {}
        for s in SPLITS:
            shards = sorted(Path(n).name for n in names if n.startswith(f'competition/{s}/impressions/part-') and n.endswith('parquet'))
            totals[s] = len(shards)
            if s == 'train':
                for seed in (666,42,2026):
                    run = json.loads((R02/f'seed-{seed}'/'run.json').read_text())
                    assert sorted(run['pretraining']['parts']) == shards
                    assert run['pretraining']['feeds'] == 3151208 and run['pretraining']['candidates']==246745836
                    assert run['source_sha256']['neural_data.py']==hashlib.sha256((ROOT/'neural_data.py').read_bytes()).hexdigest()
        extra = [n for n in names if n not in ('competition/readme.md','competition/sample_submission.parquet') and
                 n.split('/')[1] not in SPLITS]
        assert len(names) == 651 and totals == dict(train=512,val=64,test=64) and not extra
    raw = pl.scan_parquet(str(SPLITS['val']/'impressions/*.parquet')).select('feed_id','item_id','target').collect()
    keys = raw.explode('item_id','target').sort('feed_id','item_id')
    assert len(raw) == 14423 and len(keys) == 1389971
    archived,meta,_,scores,*_ = reference()
    selected = keys.join(archived.select('feed_id').unique(),on='feed_id',how='semi').sort('feed_id','item_id')
    assert selected.cast(archived.select('feed_id','item_id','target').schema).equals(archived.select('feed_id','item_id','target'))
    scorer = module('official_score',LOCAL/'baseline/calculate_metrics.py')
    groups = {}
    for early in (True,False):
        mask = archived['tuning'] == early
        m = scorer.metrics(selected.filter(mask).with_columns(pl.Series('score',scores[mask.to_numpy()])))
        groups['early' if early else 'late'] = {k:m[k] for k in ('groups','rows','ndcg','ndcg_at_30','independent_numpy_check')}
    tensors = module('source_tensors',LOCAL/'baseline/neural_baseline.py')
    result = dict(archive_member_count=len(names),archived_shards=totals,unexplained_paths=extra,
                  r02_complete_shards_in_each_seed=True,r02_loader_sha256=run['source_sha256']['neural_data.py'],
                  val_feeds=len(raw),val_candidates=len(keys),metrics_from_official_raw_targets=groups,
                  tensors={s:audit_tensors(s,r,tensors) for s,r in SPLITS.items()})
    (SOURCE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
