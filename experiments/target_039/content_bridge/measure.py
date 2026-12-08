"""Read-only audit of the official candidate and history vector roles."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

VAL = Path('/tmp/avito-model-plan/real_val')
TRAIN = Path('/tmp/avito-ml-cup-2026/neural-raw/train')
FIT_END = 1790110848
TUNE_END = 1790233728
REFERENCE = Path('/tmp/avito-fulltrain/results/train-r02/ensemble-validation.parquet')
KEYS = ['feed_id','item_id']
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import checked_scores, ordinal, per_feed_ndcg


def roles(frame, history=False):
    prefix = 'history__' if history else ''
    names = [f'{prefix}item_id', f'{prefix}item_id__embedding_idx']
    return (frame.select('timestamp', *names).explode(names)
            .rename(dict(zip(names, ('item_id', 'ix'), strict=True)))
            .filter(pl.col('item_id') > 0))


def per_item(rows, name):
    return (rows.filter(pl.col('ix') >= 0).group_by('item_id').agg(
        pl.col('ix').min().alias(name), pl.col('ix').max().alias(f'{name}_max')))


def paired_idx(target, left, right):
    overlap = target.filter(pl.col(left).is_not_null() & pl.col(right).is_not_null())
    return {
        'overlap_items': len(overlap),
        'multi_index_in_first_role': int((overlap[left] != overlap[f'{left}_max']).sum()),
        'multi_index_in_second_role': int((overlap[right] != overlap[f'{right}_max']).sum()),
        'different_minimum_index': int((overlap[left] != overlap[right]).sum()),
        'different_maximum_index': int((overlap[f'{left}_max'] != overlap[f'{right}_max']).sum()),
    }


def vectors(directory):
    meta = json.loads((directory / 'data.meta').read_text())
    return np.memmap(directory / 'data.memmap', mode='r', dtype=meta['dtype'], shape=tuple(meta['shape']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    r_files = sorted((VAL / 'impressions').glob('*.parquet'))
    p_files = sorted((TRAIN / 'impressions').glob('*.parquet'))
    if (len(r_files), len(p_files)) != (64,16):
        raise ValueError('Expected fixed local official samples')
    r = pl.scan_parquet(r_files)
    epochs = r.select(pl.col('timestamp').min(), pl.col('timestamp').max().alias('end')).collect()
    p = pl.scan_parquet(p_files)
    if p.select(pl.col('timestamp').max()).collect().item() >= epochs['timestamp'].item():
        raise ValueError('Expected production data strictly before randomized validation')
    ids = r.select('item_id').explode('item_id').filter(pl.col('item_id') > 0).unique().collect()['item_id'].implode()
    block = r.filter(pl.col('user_id') > 0).select(pl.col('user_id').unique()).collect()['user_id'].implode()
    held_users = (r.filter((pl.col('timestamp') > FIT_END) & (pl.col('user_id') > 0))
                  .select(pl.col('user_id').unique()).collect()['user_id'].implode())
    allowed = p.filter((pl.col('user_id') > 0) & ~pl.col('user_id').is_in(block))
    early_donors = r.filter((pl.col('timestamp') <= FIT_END) & (pl.col('user_id') > 0)
                            & ~pl.col('user_id').is_in(held_users))
    rc = roles(r)
    rh = roles(r, history=True).filter(pl.col('item_id').is_in(ids))
    pc = roles(allowed).filter(pl.col('item_id').is_in(ids))
    ph = roles(allowed, history=True).filter(pl.col('item_id').is_in(ids))
    qh = roles(early_donors, history=True).filter(pl.col('item_id').is_in(ids))
    indexed = pl.collect_all([per_item(x, name) for x, name in ((rc, 'rc'), (rh, 'rh'), (pc,'pc'), (ph,'ph'), (qh,'qh'))])
    table = ids.explode().to_frame()
    for form in indexed:
        table = table.join(form, how='left', on='item_id', validate='1:1')
    report = {'role_comparison': {'same_r_split':paired_idx(table,'rc','rh'),
                                  'same_p_split_for_r_ids':paired_idx(table,'pc','ph')},
              'randomized_slices':{}}
    candidate_columns = ['item_id', 'item_id__embedding_idx', 'target']
    held = (r.filter(pl.col('timestamp') > FIT_END)
            .select('feed_id', 'timestamp', *candidate_columns).explode(candidate_columns)
            .rename({'item_id__embedding_idx':'ix'}).collect()
            .with_columns(pl.col(KEYS).cast(pl.Int64), pl.col('target').cast(pl.Int8))
            .sort(KEYS))
    reference = checked_scores(REFERENCE, labels=True)
    if not held.select(*KEYS, 'target').equals(reference.select(*KEYS, 'target')):
        raise ValueError('Frozen scores do not cover the held candidates')
    rc_eval = (held.with_columns(reference['score']).with_columns(pl.col('item_id').cast(pl.Int32))
               .join(table,on='item_id',validate='m:1'))
    pv = vectors(TRAIN / 'item_embeddings')
    rv = vectors(VAL)
    for name, member in [('early', pl.col('timestamp') <= TUNE_END),
                         ('late', pl.col('timestamp') > TUNE_END)]:
        frame = rc_eval.filter(member)
        no_vec = frame['ix'] < 0
        known = ~no_vec.to_numpy()
        zero_vec = np.zeros(len(frame), dtype=bool)
        zero_vec[known] = ~(rv[frame['ix'].to_numpy()[known]] != 0).any(axis=1)
        zero_vec = pl.Series(zero_vec)
        past_c = frame['pc'].is_not_null()
        past_h = frame['ph'].is_not_null()
        hist_only = ~past_c & past_h
        early_h = frame['qh'].is_not_null()
        paired = frame.filter(hist_only & ~no_vec).select('item_id','ix','ph').unique('item_id').sort('item_id')
        old = pv[paired['ph'].to_numpy()].astype(np.float32)
        now = rv[paired['ix'].to_numpy()].astype(np.float32)
        norms = np.linalg.norm(old, axis=1) * np.linalg.norm(now, axis=1)
        cmp = norms > 0
        unit_cos = ((old[cmp] * now[cmp]).sum(1)/norms[cmp]).clip(-1, 1)
        changed = paired["item_id"].to_numpy()[cmp][unit_cos < .95]
        missing = (no_vec & hist_only).to_numpy()
        recovered = missing.copy()
        recovered[missing] = (pv[frame['ph'].to_numpy()[missing].astype(np.int64)] != 0).any(axis=1)
        significant = (~no_vec).to_numpy() & hist_only.to_numpy() & np.isin(frame['item_id'].to_numpy(), changed)
        supported = recovered | significant
        f, i, y, score = (frame[x].to_numpy() for x in ('feed_id','item_id','target','score'))
        order = ordinal(f, i, score)
        oracle = order + np.where(supported, 1000 * (2.0 * y - 1.0), 0)
        base = per_feed_ndcg(f, y, order)[1]
        ideal = per_feed_ndcg(f, y, oracle)[1]
        report['randomized_slices'][name] = {
            'rows': len(frame), 'production_prior_candidate': int(past_c.sum()),
            'production_only_history': int(hist_only.sum()),
            'randomized_earlier_history': int(early_h.sum()),
            'missing_current_index': int(no_vec.sum()),
            'zero_vector_with_current_index': int(zero_vec.sum()),
            'zero_vector_with_production_history_only': int((zero_vec & hist_only).sum()),
            'missing_recoverable_from_production_candidate': int((no_vec & past_c).sum()),
            'missing_recoverable_from_production_history_only': int((no_vec & hist_only).sum()),
            'missing_recoverable_from_earlier_randomized_history': int((no_vec & early_h).sum()),
            'history_only_old_to_current_overlap': int(cmp.sum()),
            'history_only_old_to_current_exact_byte_matches': int(np.all(old[cmp] == now[cmp],axis=1).sum()),
            'history_only_old_to_current_cos': np.quantile(unit_cos,[.01,.10,.50,.90]).tolist(),
            'history_only_old_to_current_cos_below_095': len(changed),
            'candidate_rows_at_history_only_old_to_current_cos_below_095': int(significant.sum()),
            'missing_current_index_recoverable_nonzero_from_history_only': int(recovered.sum()),
            'material_or_recoverable_positive_rows': int((supported & (y > 0)).sum()),
            'material_or_recoverable_feeds': int(np.unique(f[supported]).size),
            'material_or_recoverable_label_oracle_delta_ndcg': float((ideal-base).mean()),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
