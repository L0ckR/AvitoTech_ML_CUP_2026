"""Compare external test forecasts to the 20% run and blend their within-feed ranks."""

import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from . import public, verify
from .release20 import HERE, checked, digest, read_json


def describe(frame, replay):
    scores = frame['score'].to_numpy()
    ranks = frame.select(pl.col('score').rank('average').over('feed_id')).to_series().to_numpy()
    ordinal = replay.ordinal(np.lexsort((-replay.item, scores, replay.feed)))
    counts = frame.group_by('feed_id').agg(pl.len().alias('rows'), pl.col('score').n_unique().alias('unique'))
    summary = dict(quantile_probabilities=[0, .01, .25, .5, .75, .99, 1],
                   quantiles=np.quantile(scores, [0, .01, .25, .5, .75, .99, 1]).tolist(),
                   mean=float(scores.mean(dtype='f8')), std=float(scores.std(dtype='f8')),
                   feeds_with_ties=counts.filter(pl.col('rows') > pl.col('unique')).height,
                   constant_feeds=counts.filter(pl.col('unique') == 1).height,
                   extra_rows_with_tied_scores=int((counts['rows'] - counts['unique']).sum()))
    return ranks, ordinal, summary


def compare(replay, a, b):
    mid_a, ord_a = a
    mid_b, ord_b = b
    center = (replay.maximum + 1.) / 2
    x, y = mid_a - center, mid_b - center
    starts = replay.starts
    cov = np.add.reduceat(x * y, starts)
    denom = np.sqrt(np.add.reduceat(x*x, starts) * np.add.reduceat(y*y, starts))
    ok = denom > 0
    top_a, top_b = ord_a > replay.maximum - 10, ord_b > replay.maximum - 10
    overlap = np.add.reduceat((top_a & top_b).astype('i4'), starts) / np.minimum(replay.sizes, 10)
    top1_equal = int(np.count_nonzero((ord_a == replay.maximum) & (ord_b == replay.maximum)))
    return dict(mean_feed_spearman=float(np.mean(cov[ok] / denom[ok])), spearman_feeds=int(ok.sum()),
                top1_equal_feeds=top1_equal, top1_agreement=top1_equal / len(starts),
                mean_top10_overlap=float(overlap.mean()), exact_top10_sets=int(np.count_nonzero(overlap == 1)))


def run(e155, e125b, output, weights, *, leader_path=None):
    output.mkdir(parents=True, exist_ok=True)
    template = pl.read_parquet(public.TEMPLATE, columns=public.KEYS)
    keys = template.sort(public.KEYS)
    replay = public.Replay(keys)
    if keys.n_unique() != len(keys):
        raise ValueError('Duplicated official candidate keys')
    local = HERE / 'result-20pct'
    receipt = {r['filename']: r for r in read_json(local / 'public-ods.json')['submissions']}
    paths = dict(leader=leader_path or local / 'submission.parquet', E155=e155, E125b=e125b)
    if leader_path is None:
        paths['fdx'] = local / 'submission-fdx.parquet'
    ranks, parents = {}, {}
    for model, path in paths.items():
        local_result = receipt.get(path.name) if leader_path is None and model in ('leader', 'fdx') else None
        if local_result:
            checked(path, local_result['local_sha256'])
        frame = public.read_score(path, keys)
        mid, ordinal, stats = describe(frame, replay)
        ranks[model] = mid, ordinal
        parents[model] = dict(file=str(path.resolve()), sha256=digest(path), score_summary=stats,
                              known_public_ndcg=local_result['public_ndcg'] if local_result else None)
    pairs = {f'{a}__{b}': compare(replay, ranks[a], ranks[b]) for a, b in combinations(ranks, 2)}
    votes = dict(zip(('leader', 'E155', 'E125b'), weights, strict=True))
    if any(w < 0 for w in weights) or sum(weights) != 100:
        raise ValueError('Rank weights must be nonnegative integer percentages summing to 100')
    # With twice the average rank every within-feed vote is integer, including tied inputs.
    total = sum(w * (2*ranks[name][0]).astype('i8') for name, w in votes.items())
    incumbent = ranks['leader'][1]
    score = replay.ordinal(np.lexsort((-replay.item, incumbent, total, replay.feed)))
    frame = keys.with_columns(pl.Series('score', score.astype('f4')))
    name = 'submission-' + '-'.join(f'{key.lower()}{w}' for key, w in votes.items()) + '.parquet'
    with TemporaryDirectory(dir=output) as temp:
        raw = Path(temp) / 'raw.parquet'
        frame.write_parquet(raw)
        saved = Path(temp) / name
        write_submission(frame, public.TEMPLATE, saved)
        verified = verify.verify_submission(saved, public.TEMPLATE, raw, 'score')
        # Replay the same weighted ranks through Polars, independently of NumPy's sorting.
        inputs = keys.with_columns([pl.Series(key, ranks[key][0]) for key in votes])
        validate = inputs.with_columns(sum(pl.col(key)*w for key, w in votes.items()).alias('sum'))
        ordered = validate.sort(['feed_id', 'sum', 'leader', 'item_id'], descending=[False, False, False, True])
        check = ordered.with_columns(pl.col('sum').cum_count().over('feed_id').alias('expected')).sort(public.KEYS)
        np.testing.assert_array_equal(check['expected'].to_numpy(), score)
        saved.replace(output / name)
    report = dict(rows=len(keys), feeds=len(replay.starts), template_sha256=verified['template_sha256'],
                  template_keys_verified=True, parents=parents, test_rank_comparisons=pairs,
                  weights_percent=votes, rank_method='Within-feed mean rank. Final ties use leader rank, then smaller item_id.',
                  submission=name, submission_sha256=digest(output / name),
                  saved_order_and_scores_verified=True, independent_rank_replay=True,
                  changes_vs_leader=replay.changes(incumbent, score),
                  ensemble_vs_leader=compare(replay, ranks['leader'], (score, score)),
                  validation_ndcg=None, public_ndcg=None)
    write_json(output / 'comparison.json', report)
    print(name, report['changes_vs_leader'], flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--e155', required=True, type=Path)
    parser.add_argument('--e125b', required=True, type=Path)
    parser.add_argument('--leader', type=Path, help='Submission supplying the local rank vote')
    parser.add_argument('--output', type=Path, default=HERE / 'external-20pct')
    parser.add_argument('--weights', nargs=3, type=int, default=(80, 10, 10), metavar=('LEADER', 'E155', 'E125B'))
    args = parser.parse_args()
    run(args.e155, args.e125b, args.output, args.weights, leader_path=args.leader)
