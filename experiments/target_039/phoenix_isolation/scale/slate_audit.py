"""Measure residual slate dependence after Phoenix attention masking, without target metrics."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from experiments.target_039.phoenix_isolation.measure import isolate
from experiments.target_039.terminal_mask.measure import FEATURES, VAL, load_data, score
from experiments.target_039.retrieval.measure import load_vectors
from features import CANDIDATE_COLUMNS, candidate_features
from neural_model import HistoryRanker
from neural_train import FIT_END


def run():
    torch.set_num_threads(1)
    raw_files = sorted((VAL / 'impressions').glob('*.parquet'))
    selected = (pl.scan_parquet(raw_files)
                .filter((pl.col('timestamp') > FIT_END) & (pl.col('item_id').list.len() >= 40))
                .sort('timestamp', 'feed_id').head(24).collect())
    rng = np.random.default_rng(666)
    keep = [np.sort(rng.choice(n, n // 4, replace=False)).tolist() for n in selected['item_id'].list.len()]
    small = selected.with_columns(pl.Series('keep', keep)).with_columns(
        pl.col(name).list.gather(pl.col('keep')) for name in [*CANDIDATE_COLUMNS, 'target']
    ).drop('keep')
    archived_features = pl.scan_parquet(sorted(FEATURES.glob('*.parquet'))).join(
        selected.select('feed_id').lazy(), on='feed_id', how='semi').collect()
    vectors = load_vectors(VAL)
    anchor = torch.load('/tmp/avito-fulltrain/results/train-r02/seed-666/pretrained.pt', map_location='cpu', weights_only=True)
    model = HistoryRanker(**anchor['model_params'])
    model.load_state_dict(anchor['state_dict'], strict=True)
    keys = ['feed_id', 'item_id', 'target']
    with TemporaryDirectory(prefix='phoenix-slate-audit-') as temp:
        directory = Path(temp)
        source, trimmed = directory / 'source.parquet', directory / 'trimmed.parquet'
        selected.write_parquet(source)
        small.write_parquet(trimmed)
        reduced_features = candidate_features(trimmed, vectors)
        with isolate(model):
            all_rows = score(model, load_data(VAL, archived_features, anchor, [source]), np.arange(24), 8)
            reused = score(model, load_data(VAL, archived_features, anchor, [trimmed]), np.arange(24), 8)
            fresh = score(model, load_data(VAL, reduced_features, anchor, [trimmed]), np.arange(24), 8)
    held_scores = all_rows.join(reused.select(keys), on=keys, how='semi').sort(keys[:2])
    if not held_scores.select(keys).equals(reused.select(keys)) or not reused.select(keys).equals(fresh.select(keys)):
        raise ValueError('Different candidate keys')
    baseline, recomputed, fixed = [s['score'].to_numpy() for s in [held_scores, fresh, reused]]
    np.testing.assert_allclose(baseline, fixed, rtol=0, atol=5e-6)
    d = np.abs(baseline - recomputed)
    best = [frame.sort('feed_id', 'score', 'item_id', descending=[False, True, False])
            .unique('feed_id', keep='first', maintain_order=True)['item_id'].to_numpy() for frame in (held_scores, fresh)]
    return {'feeds': len(selected), 'kept_slate_rows': len(held_scores), 'original_slate_rows': len(all_rows),
            'iso_max_kept_feature_score_drift': float(np.abs(baseline - fixed).max()),
            'iso_mean_recomputed_feature_score_drift': float(d.mean()), 'iso_p95_recomputed_feature_score_drift': float(np.quantile(d, .95)),
            'iso_max_recomputed_feature_score_drift': float(d.max()), 'changed_top1_among_retained_candidates': int((best[0] != best[1]).sum())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    path = parser.parse_args().output
    path.write_text(json.dumps(run(), indent=2) + '\n')
    print(path.read_text(), end='')
