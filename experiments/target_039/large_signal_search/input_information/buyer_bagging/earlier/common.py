"""Shared buyer-group bagging and compute-matched controls for both chronological stages."""
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from neural_model import HistoryRanker, ranking_loss
from ....r02_tuning.run import prepare_batch, schedule, write

SEEDS = (42, 666, 2026)
PARTITION_SALT = 96327


def configure():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def digest(rows):
    return hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest()


def partition(feeds, users, ids):
    """Assign intact known buyers to three approximately equal counts of feeds."""
    keys = np.where(users[ids] > 0, users[ids].astype('i8'), -1 - feeds[ids].astype('i8'))
    groups, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(PARTITION_SALT)
    randomized = rng.permutation(len(groups))
    by_count = randomized[np.argsort(-counts[randomized], kind='stable')]
    loads = [0, 0, 0]
    assignment = np.empty(len(groups), 'i1')
    for group in by_count:
        fold = int(np.argmin(loads))
        assignment[group] = fold
        loads[fold] += int(counts[group])
    assert max(loads) - min(loads) <= counts.max()
    return assignment[inverse]


def load_model(state, weights):
    model = HistoryRanker(**state['model_params'])
    model.load_state_dict(weights, strict=True)
    return model.cuda()


def save_weights(path, model):
    temp = path.with_suffix('.tmp')
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temp)
    os.replace(temp, path)


def weights_mean(states):
    out = {}
    for k, first in states[0].items():
        x = [state[k] for state in states]
        if torch.is_floating_point(first):
            out[k] = torch.stack([w.double() for w in x]).mean(0).to(first.dtype)
        else:
            assert all(torch.equal(first, w) for w in x)
            out[k] = first
    return out


def batch_gpu(z, rows):
    batch, _ = prepare_batch(z, rows, False)
    return {k: v.cuda() for k, v in batch.items()}


@torch.inference_mode()
def predict(z, model, ids, rows):
    model.eval()
    d = z['data']
    sizes = np.diff(d.offsets)
    history = np.diff(d.history_offsets)
    ids = ids[np.lexsort((sizes[ids], history[ids] // 32, sizes[ids] // 32))]
    dest = np.full(len(z['src']), np.nan, np.float32)
    for k in range(0, len(ids), 32):
        group = ids[k:k + 32]
        batch = batch_gpu(z, group)
        val = model(batch)[~batch['candidate_padding']].float().cpu().numpy()
        out_rows = np.concatenate([np.arange(d.offsets[i], d.offsets[i + 1]) for i in group])
        dest[out_rows] = val
    out = dest[z['src'][rows]]
    assert np.isfinite(out).all() and len(rows) == np.count_nonzero(np.isfinite(dest))
    return out


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resume_note(z, state, roster, checkpoints, seed, member):
    """Older interrupted callers may explicitly attest files from this same run."""
    directory = next(iter(checkpoints.values())).parent
    permit_path = directory / f'resume-{seed}.json'
    permit = json.loads(permit_path.read_text()) if permit_path.exists() else {}
    plan = schedule(z['data'], roster, max(checkpoints), seed=seed + 1009 * member)
    feed_ids = z['data'].feeds['feed_id'].to_numpy()
    notes = {}
    for step, path in checkpoints.items():
        if not path.exists():
            return None
        order = digest(feed_ids[plan[:step].ravel()])
        receipt_path = path.with_suffix('.json')
        if receipt_path.exists():
            note = json.loads(receipt_path.read_text())
            if note.get('order_sha256') != order or note.get('weights_sha256') != file_digest(path):
                return None
        elif permit.get('weights', {}).get(path.name) == file_digest(path) and permit.get('order', {}).get(path.name) == order:
            weights = torch.load(path, weights_only=True, map_location='cpu')
            parents = state['state_dict']
            assert set(weights) == set(parents)
            assert all(weights[k].shape == parents[k].shape and torch.isfinite(weights[k]).all() for k in weights)
            assert all(not torch.equal(weights[k], parents[k]) for k in weights)
            note = dict(steps=step, visits=step * 32, distinct=len(roster),
                        order_sha256=order, weights_sha256=file_digest(path),
                        resumed_from_interrupted_local_run=True)
            write(receipt_path,note)
        else:
            return None
        notes[path.stem] = note
    return notes


def attest_interrupted_bags(z, seed, ids, work, members):
    """Caller observed these exact files finish before terminating its own process."""
    work = Path(work)
    feeds, users = (z['data'].feeds[k].to_numpy() for k in ('feed_id','user_id'))
    folds = partition(feeds, users, ids)
    steps = math.ceil(4 * len(ids) / (3 * 32))
    receipt = {'weights':{}, 'order':{}}
    for k in members:
        assert k in (0,1,2)
        path = work / f'seed-{seed}-bag{k}.pt'
        plan = schedule(z['data'],ids[folds!=k],steps,seed=seed+1009*k)
        receipt['weights'][path.name] = file_digest(path)
        receipt['order'][path.name] = digest(feeds[plan.ravel()])
    write(work / f'resume-{seed}.json', receipt)


def train(z, state, roster, checkpoints, seed, member):
    steps = max(checkpoints)
    rng_seed = seed + 1009 * member
    plan = schedule(z['data'], roster, steps, seed=rng_seed)
    model = load_model(state, state['state_dict']).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    summary = {}
    start = time.monotonic()
    for step, chunk in enumerate(plan):
        opt.zero_grad(set_to_none=True)
        for micro, rows in enumerate(np.split(chunk, 2)):
            torch.manual_seed(rng_seed * 10000000 + step * 4 + micro)
            batch = batch_gpu(z, rows)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(batch)
                loss = ranking_loss(logits, batch['target'], batch['candidate_padding'], kind='listnet')
            (loss * .5).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        finished = step + 1
        if finished in checkpoints:
            path = checkpoints[finished]
            save_weights(path, model)
            seen = plan[:finished].ravel()
            cover = np.unique(seen)
            assert np.array_equal(cover, np.sort(roster))
            actual_ids = z['data'].feeds['feed_id'].to_numpy()[seen]
            summary[path.stem] = dict(steps=finished, visits=len(seen), distinct=len(cover),
                                      order_sha256=digest(actual_ids), weights_sha256=file_digest(path),
                                      seconds=time.monotonic() - start)
            write(path.with_suffix('.json'), summary[path.stem])
    return summary


def run_family(z, state, seed, ids, hold, work):
    """Export seed-{seed}.npz with rows, production, bag0..2/full0..2, bag_weights/full_weights, full2pass/full_long.

    'rows' index the canonical z['feed']/z['it'] arrays at the union of ids and hold.
    'row_fold' is 0..2 on training feeds and -1 on held feeds. Fold k is the OOB set of bagk.
    'full0/1/2' use equal per-member update counts. All values are absolute FP32 logits.
    """
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    assert state['normalization'] == z['p']['normalization']
    assert state['model_params'] == z['p']['model_params']
    feeds, users = (z['data'].feeds[k].to_numpy() for k in ('feed_id', 'user_id'))
    assert not np.intersect1d(ids, hold).size
    assert not np.intersect1d(users[ids][users[ids] > 0], users[hold][users[hold] > 0]).size
    folds = partition(feeds, users, ids)
    known = users[ids] > 0
    for k in range(3):
        assert not np.intersect1d(users[ids][known & (folds == k)], users[ids][known & (folds != k)]).size
    include = np.r_[ids, hold]
    rows = np.flatnonzero(np.isin(z['feed'], feeds[include]))
    by_feed = dict(zip(feeds[ids].tolist(), folds.tolist()))
    row_fold = np.fromiter((by_feed.get(k, -1) for k in z['feed'][rows]), dtype=np.int8, count=len(rows))
    short = math.ceil(4 * len(ids) / (3 * 32))
    standard = math.ceil(2 * len(ids) / 32)
    result = dict(rows=rows, row_fold=row_fold)
    summary = dict(partition_salt=PARTITION_SALT, folds=np.bincount(folds, minlength=3).tolist(),
                   fold_feeds_sha256=[digest(feeds[ids[folds == k]]) for k in range(3)],
                   training_ids_sha256=digest(feeds[ids]), hold_ids_sha256=digest(feeds[hold]),
                   unknown_train=int((users[ids] <= 0).sum()), unknown_hold=int((users[hold] <= 0).sum()),
                   device=torch.cuda.get_device_name(0), short=short, standard=standard,
                   long=3 * short, checkpoints={})
    prefix = f'seed-{seed}'
    def export(model, name):
        result[name] = predict(z, model, include, rows)

    native = load_model(state, state['state_dict'])
    export(native, 'production')
    del native
    for kind in ('bag', 'full'):
        paths = []
        for member in range(3):
            name = f'{kind}{member}'
            dest = work / f'{prefix}-{name}.pt'
            checkpoints = {short: dest}
            if kind == 'full' and member == 0:
                for count, tag in ((standard, 'full2pass'), (3 * short, 'full_long')):
                    checkpoints[count] = work / f'{prefix}-{tag}.pt'
            roster = ids[folds != member] if kind == 'bag' else ids
            note = resume_note(z, state, roster, checkpoints, seed, member)
            if note is None:
                note = train(z, state, roster, checkpoints, seed, member)
            summary['checkpoints'].update(note)
            paths.append(dest)
            for path in checkpoints.values():
                model = load_model(state, torch.load(path, weights_only=True, map_location='cpu'))
                export(model, path.stem[len(prefix) + 1:])
                del model
                torch.cuda.empty_cache()
            print(prefix, name, 'completed', flush=True)
        means = weights_mean([torch.load(path, weights_only=True, map_location='cpu') for path in paths])
        model = load_model(state, means)
        save_weights(work / f'{prefix}-{kind}_weights.pt', model)
        export(model, kind + '_weights')
        del model
    file = work / f'{prefix}.npz'
    temp = work / f'{prefix}-writing.npz'
    np.savez(temp, **result)
    os.replace(temp, file)
    write(work / f'{prefix}.json', summary)
    return file
