"""Audit full-width Phoenix masks and compare two full randomized-label adaptations."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.phoenix_isolation.measure import isolate
from experiments.target_039.terminal_mask import measure as reference
from experiments.target_039.terminal_mask.measure import FEATURES, VAL, evaluate, fit, load_data, score
from neural_data import collate_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END, TUNE_END

ORIGINAL = Path('/tmp/avito-fulltrain/results/train-r02')
SEEDS = (666, 42)
NAMES = ('standard', 'isolation')
WEIGHT = 'encoder.layers.0.self_attn.in_proj_weight'


def make_plan(data, fit_indices, seed):
    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(fit_indices)
    history, slate = np.diff(data.history_offsets)[order], np.diff(data.offsets)[order]
    order = order[np.lexsort((slate // 16, history // 32))]
    batches = np.array_split(order, np.arange(32, len(order), 32))
    plan = [batches[i] for i in rng.permutation(len(batches))]
    np.testing.assert_array_equal(np.sort(np.concatenate(plan)), fit_indices)
    return plan


def create_model(checkpoint, seed):
    torch.manual_seed(seed)
    model = HistoryRanker(**checkpoint['model_params'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model


def audit_mask(model, data, fit_indices):
    sizes = np.diff(data.offsets)
    history = np.diff(data.history_offsets)
    fixture = fit_indices[(sizes[fit_indices] > 4) & (history[fit_indices] > 0)][:16]
    original = collate_feeds([data[int(i)] for i in fixture])
    candidates = [k for k in original if k.startswith('candidate_')]
    reverse = torch.arange(original['candidate_padding'].shape[1] - 1, -1, -1)
    permuted = {k: v[:, reverse] if k in candidates else v for k, v in original.items()}
    singleton = {k: v[:, :1] if k in candidates else v for k, v in original.items()}
    model.eval()
    embedding = original['candidate_embeddings'].float().requires_grad_()
    batch = {**original, 'candidate_embeddings': embedding}
    base = model(batch)
    base_grad, = torch.autograd.grad(base[:, 0].sum(), embedding)
    with isolate(model):
        isolated = model(batch)
        isolated_grad, = torch.autograd.grad(isolated[:, 0].sum(), embedding)
        with torch.no_grad():
            solo = model(singleton)
            reordered = model(permuted)[:, reverse]
    torch.testing.assert_close(isolated[:, :1], solo, atol=5e-6, rtol=0)
    torch.testing.assert_close(isolated, reordered, atol=5e-6, rtol=0)
    padded = original['candidate_padding']
    actual = {
        'feeds': len(fixture), 'valid_candidates': int((~padded).sum()), 'padded_candidates': int(padded.sum()),
        'max_solo_delta': float((isolated[:, :1] - solo).detach().abs().max()),
        'max_permutation_delta': float((isolated - reordered).detach().abs().max()),
        'maximum_grad_to_valid_other_candidate_standard': float(base_grad[:, 1:][~padded[:, 1:]].abs().max()),
        'maximum_grad_to_valid_other_candidate_isolated': float(isolated_grad[:, 1:][~padded[:, 1:]].abs().max()),
        'maximum_grad_to_self_isolated': float(isolated_grad[:, 0].abs().max()),
        'maximum_grad_to_padded_candidate_standard': float(base_grad[padded].abs().max()),
        'maximum_grad_to_padded_candidate_isolated': float(isolated_grad[padded].abs().max()),
    }
    if (actual['maximum_grad_to_valid_other_candidate_isolated'] != 0 or
            actual['maximum_grad_to_valid_other_candidate_standard'] <= 0 or
            actual['maximum_grad_to_self_isolated'] <= 0 or
            actual['maximum_grad_to_padded_candidate_standard'] != 0 or
            actual['maximum_grad_to_padded_candidate_isolated'] != 0):
        raise ValueError(actual)
    return actual


def add_equal_ensemble(all_predictions):
    for arm in NAMES:
        one, two = [all_predictions[f'{arm}_{s}'] for s in SEEDS]
        keys = ['feed_id', 'item_id', 'target']
        if not one.select(keys).equals(two.select(keys)):
            raise ValueError('Seed prediction candidate keys or labels differ')
        f, i = [one[k].to_numpy() for k in keys[:2]]
        ranks = ordinal(f, i, one['score'].to_numpy()) + ordinal(f, i, two['score'].to_numpy())
        all_predictions[arm] = one.with_columns(pl.Series('score', ranks))


def comparisons(seeds, include_ensemble):
    suffixes = [f'_{s}' for s in seeds] + ([''] if include_ensemble else [])
    pairs = []
    for suffix in suffixes:
        standard, isolated = f'standard{suffix}', f'isolation{suffix}'
        blend_standard, blend_isolated = f'preserve_sid_{standard}', f'preserve_sid_{isolated}'
        pairs.extend(((isolated, standard), (standard, 'r02'), (isolated, 'r02'),
                      (blend_isolated, blend_standard), (blend_standard, 'sid'), (blend_isolated, 'sid')))
    return pairs


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    report, predictions = {}, {}
    for seed in SEEDS:
        anchor = ORIGINAL / f'seed-{seed}/pretrained.pt'
        source_check = Path('solution/history-neural-fulltrain-r02') / f'seed-{seed}/pretrained.pt'
        chk = torch.load(anchor, map_location='cpu', weights_only=True)
        archive = json.loads(anchor.with_name('run.json').read_text())
        source = archive['pretraining']
        sha = digest(anchor)
        if (chk['epoch'], chk['model_params']['history_limit'], source['feeds'], len(source['parts'])) != (0, 256, 3151208, 512):
            raise ValueError('Expected untouched r02 production checkpoint and pretraining provenance')
        if source_check.is_file() and digest(source_check) != sha:
            raise ValueError('Different artifacts for the same original production checkpoint')
        data = load_data(VAL, FEATURES, chk)
        time_ids = data.feeds['timestamp'].to_numpy()
        earlier = np.flatnonzero(time_ids <= FIT_END)
        held = np.flatnonzero(time_ids > FIT_END)
        users = data.feeds['user_id'].to_numpy()
        fit_indices = earlier[(users[earlier] <= 0) | ~np.isin(users[earlier], users[held])]
        if (len(earlier), (time_ids[held] <= TUNE_END).sum(), (time_ids[held] > TUNE_END).sum()) != (7543, 2069, 4811):
            raise ValueError('Official randomized time waves changed')
        plan = make_plan(data, fit_indices, seed)
        reference.SEED = seed
        preflight = audit_mask(create_model(chk, seed), data, fit_indices)
        report[seed] = dict(anchor_sha256=sha, production_feeds=source['feeds'], production_shards=len(source['parts']),
                            fit_feeds=len(fit_indices), excluded_fit_feeds=len(earlier) - len(fit_indices),
                            planned_steps=len(plan), mask_preflight=preflight, training={})
        print(json.dumps({'seed': seed, **report[seed]}), flush=True)
        for arm in NAMES:
            model = create_model(chk, seed)
            trained_at = time.monotonic()
            with isolate(model) if arm == 'isolation' else nullcontext():
                stats = fit(model, data, plan, None, None, stage=1)
                if stats['actual_steps'] != len(plan) or stats['positive_feeds_in_loss'] != len(fit_indices):
                    raise ValueError(stats)
                stats['train_seconds'] = time.monotonic() - trained_at
                stats['encoder_delta_l2'] = float(torch.linalg.vector_norm(model.state_dict()[WEIGHT] - chk['state_dict'][WEIGHT]))
                if stats['encoder_delta_l2'] <= 0:
                    raise ValueError('Encoder stayed unchanged after training')
                print(json.dumps({'seed': seed, 'arm': arm, **stats}), flush=True)
                predictions[f'{arm}_{seed}'] = score(model, data, held, 32)
                stats['train_and_score_seconds'] = time.monotonic() - trained_at
            report[seed]['training'][arm] = stats
        individual = {key: value for key, value in predictions.items() if key.endswith(f'_{seed}')}
        paired = evaluate(data, individual, comparisons((seed,), False))
        args.output.with_name(f'seed-{seed}.json').write_text(json.dumps({'run': report[seed], 'splits': paired}, indent=2) + '\n')
        print(json.dumps({'seed': seed, 'ndcg': {split: value['ndcg'] for split, value in paired.items()}}), flush=True)
    add_equal_ensemble(predictions)
    args.output.write_text(json.dumps({'seeds': report, 'splits': evaluate(data, predictions, comparisons(SEEDS, True)),
                                       'elapsed_seconds': time.monotonic() - start}, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
