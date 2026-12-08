"""Compare ListNet and fixed-count likelihood gradients on archived r02 logits."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logsumexp, softmax

ARCHIVE = Path('/tmp/avito-fulltrain/results/train-r02')
RAW = Path('/tmp/avito-model-plan/real_val')
KEYS = ('feed_id', 'item_id')
SEEDS = (666, 42, 2026)
FIT_END, TUNE_END = 1790110848, 1790233728


def inclusion_probabilities(logits, count):
    """Return each candidate's probability of belonging to the size-count set."""
    size = len(logits)
    prefix = np.full((size + 1, count + 1), -np.inf)
    suffix = np.full_like(prefix, -np.inf)
    prefix[:, 0] = suffix[:, 0] = 0
    for i in range(size):
        prefix[i + 1, 1:] = np.logaddexp(prefix[i, 1:], prefix[i, :-1] + logits[i])
        suffix[i + 1, 1:] = np.logaddexp(suffix[i, 1:], suffix[i, :-1] + logits[-1 - i])
    # To include candidate i, take count - 1 elements from its left and right.
    log_weight_without_i = logsumexp(prefix[:-1, :count] + suffix[-2::-1, count - 1::-1], axis=1)
    return np.exp(logits + log_weight_without_i - prefix[-1, count])


def check_probabilities():
    logits = np.array([5., -2., 1.5, -20., 3., 0.01])
    for count in range(1, len(logits) + 1):
        subsets = np.array(list(combinations(range(len(logits)), count)))
        subset_probabilities = softmax(logits[subsets].sum(axis=1))
        expected = np.bincount(subsets.ravel(), weights=np.repeat(subset_probabilities, count), minlength=len(logits))
        np.testing.assert_allclose(inclusion_probabilities(logits, count), expected, atol=1e-12, rtol=0)


def evaluate(frame):
    feeds, scores, targets = (frame[name].to_numpy() for name in ('feed_id', 'score', 'target'))
    boundaries = np.r_[0, np.flatnonzero(np.diff(feeds)) + 1, len(feeds)]
    all_l1, multi_l1, difference, cosine = [], [], [], []
    listnet_negative_mass, fixedk_negative_mass = [], []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        logits = scores[left:right].astype(np.float64)
        label = targets[left:right]
        count = int(label.sum())
        if count < 1:
            raise ValueError('The audit requires at least one observed positive per feed')
        listnet = softmax(logits) - label / count
        all_l1.append(np.abs(listnet).sum())
        if count == 1:
            difference.append(0.)
            continue
        multi_l1.append(all_l1[-1])
        probability = inclusion_probabilities(logits, count)
        if not np.isclose(probability.sum(), count, atol=1e-9, rtol=0) or probability.max() > 1 + 1e-9:
            raise ValueError('Invalid conditional inclusion probabilities')
        fixedk = (probability - label) / count
        difference.append(np.abs(fixedk - listnet).sum())
        denominator = np.linalg.norm(listnet) * np.linalg.norm(fixedk)
        if denominator > 0:
            cosine.append(float(np.dot(listnet, fixedk) / denominator))
        listnet_negative_mass.append(float(listnet[label == 0].sum()))
        fixedk_negative_mass.append(float(fixedk[label == 0].sum()))
    return {
        'l1_difference_to_listnet_l1': float(np.sum(difference) / np.sum(all_l1)),
        'l1_difference_to_listnet_l1_multi': float(np.sum(difference) / np.sum(multi_l1)),
        'multi_mean_cosine': float(np.mean(cosine)),
        'multi_cosine_quantiles': np.quantile(cosine, [.01, .05, .5, .95]).tolist(),
        'multi_mean_negative_mass_listnet': float(np.mean(listnet_negative_mass)),
        'multi_mean_negative_mass_fixedK': float(np.mean(fixedk_negative_mass)),
    }


def official_validation(raw_path):
    held = pl.scan_parquet(sorted((raw_path / 'impressions').glob('*.parquet'))).filter(pl.col('timestamp') > FIT_END)
    truth = held.select(*KEYS, 'target', 'timestamp').explode('item_id', 'target').sort(KEYS).collect()
    if (truth.height != 662210 or truth.select(pl.struct(KEYS).n_unique()).item() != truth.height
            or not all(truth.schema[name].is_integer() and truth[name].null_count() == 0 for name in KEYS)
            or not truth.schema['target'].is_integer()
            or not truth['target'].is_in([0, 1]).fill_null(False).all()):
        raise ValueError('The official held-out validation keys or binary targets changed')
    sizes = truth.group_by('feed_id').agg(pl.col('timestamp').first(), pl.col('target').sum())
    if sizes.filter(pl.col('timestamp') <= TUNE_END).height != 2069 or sizes.height != 6880 or sizes['target'].min() < 1:
        raise ValueError('Expected the two original validation slices with at least one positive per feed')
    return truth.with_columns(pl.col(*KEYS).cast(pl.Int64), pl.col('target').cast(pl.Int8))


def seed_logits(path, truth):
    frame = pl.read_parquet(path, columns=[*KEYS, 'target', 'score'])
    if (not all(frame.schema[key].is_integer() for key in (*KEYS, 'target'))
            or not frame['target'].is_in([0, 1]).fill_null(False).all()
            or not frame.schema['score'].is_float() or not frame['score'].is_finite().fill_null(False).all()):
        raise ValueError(f'Expected integer keys and binary labels with finite raw logits in {path}')
    frame = frame.with_columns(pl.col(*KEYS).cast(pl.Int64), pl.col('target').cast(pl.Int8)).sort(KEYS)
    if not frame.select(*KEYS, 'target').equals(truth.select(*KEYS, 'target')):
        raise ValueError(f'Keys or labels in {path} differ from official validation')
    return frame.with_columns(truth['timestamp'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=ARCHIVE, help='Directory with three archived seed output directories')
    parser.add_argument('--raw', type=Path, default=RAW, help='Official validation directory containing impressions')
    args = parser.parse_args()
    check_probabilities()
    truth = official_validation(args.raw)
    result = {}
    for seed in SEEDS:
        frame = seed_logits(args.archive / f'seed-{seed}' / 'validation_predictions.parquet', truth)
        result[seed] = {
            'early': evaluate(frame.filter(pl.col('timestamp') <= TUNE_END)),
            'late': evaluate(frame.filter(pl.col('timestamp') > TUNE_END)),
        }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
