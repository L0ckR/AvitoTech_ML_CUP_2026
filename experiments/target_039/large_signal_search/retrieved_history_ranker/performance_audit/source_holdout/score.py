"""Score complete, held-out train slates with the eight archived graph states on CPU."""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import polars as pl
import torch

from ... import evaluate as ev, train
from ...population.features import DIM
from ...weight_average import collect, evaluate as study, forecast, stream

WORK = train.WORK / 'source-holdout'
SEEDS = (42, 666)
ENDS = (200, 512)
STATES = ('last', 'mean')
RAW = tuple(f'{state}{seed}_{end}' for end in ENDS for state in STATES for seed in SEEDS)
RECEIPTS = {200: '519c86887e289c55e9e839f9a82f786412f82c219df99991648d083ede488e95',
            512: '394336a47f91a4eb28e9ce63ab64db38eea3b3ec5ccb7e4feb7238bcbca077fb'}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def array_digest(a, dtype):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=dtype).view('u1')).hexdigest()


def load_members():
    """Bind the exact original pool members to the archived production forecast receipts."""
    lineage = json.loads((collect.HERE / 'mean512-test-verified.json').read_text())['checkpoint_lineages']
    models, cards = {}, {}
    for end in ENDS:
        path = collect.WORK / f'{end}-val.json'
        if ev.sha(path) != RECEIPTS[end]:
            raise ValueError(f'Changed original graph validation receipt at {end}')
        archive = json.loads(path.read_text())['config']
        if (archive['window_end'], archive['device'], archive['dtype'], archive['microbatch']) != (end, 'cpu', 'bf16', 64):
            raise ValueError('Unexpected published forecasting configuration')
        for seed in SEEDS:
            last, mean, sources = forecast.parameters(seed, end)
            if len(sources) != 32 or sources != archive['sources'][str(seed)]:
                raise ValueError(f'Immutable graph window differs at {seed}/{end}')
            entry = dict(first=end - 31, last=end, seed=seed, raw_snapshots_sha=sources)
            if end == 512:
                entry['window_sha'] = ev.sha(stream.bundle(seed, end))
                if entry['window_sha'] != lineage[str(seed)]['bundle_sha']:
                    raise ValueError(f'Unexpected 512-shard bundle for seed {seed}')
            models[f'last{seed}_{end}'] = last
            models[f'mean{seed}_{end}'] = mean
            cards[f'{seed}_{end}'] = entry
    views = [m.config.view.to_rows() for m in models.values()]
    if (len(models) != 8 or len(views[0]) != 34 or any(v != views[0] for v in views)
            or any(m.training or m.inference_domain != 1 for m in models.values())):
        raise ValueError('All eight models must use the same frozen graph view and random-order inference')
    return models, cards


def blind(block):
    """Use only shape and dtype of training-only inputs. The original block is untouched."""
    result = copy.copy(block)
    result.tensors = dict(block.tensors)
    for field in ('target', 'pos', 'pos_cell'):
        result.tensors[field] = torch.zeros_like(result.tensors[field])
    return result


@torch.inference_mode()
def score_batch(batch, models):
    batch = replace(batch, target=None, position=None, domain_mix=None)
    if batch.device.type != 'cpu' or not (batch.feed_size == batch.candidate_mask.sum(1)).all():
        raise ValueError('Expected intact complete slates on CPU')
    dense = next(iter(models.values())).dense_features(batch)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        return np.column_stack([models[name](batch, dense)[batch.candidate_mask].float().numpy() for name in RAW])


def reference_parity(models):
    from ...collab_input.adapter import CollabInput
    from ...history import compact_block

    shard = train.load_shard('val', 0)
    shard.target = np.zeros(len(shard.iid), 'i1')
    shard.pos = np.zeros(len(shard.iid), 'i2')
    shard.pos_cell = np.zeros(len(shard.iid), 'u2')
    block, bank = compact_block(shard, train.vectors('val'), 'cpu')
    rows = next(train.batches(shard, np.arange(len(shard)), 64, np.random.default_rng(99), False))
    batch = CollabInput(block).convert(rows, bank)
    actual = score_batch(batch, models)
    pos = batch.candidate_row[batch.candidate_mask].numpy()
    keys = pl.DataFrame(dict(feed_id=np.repeat(shard.feed, shard.size)[pos], item_id=shard.iid[pos]))
    forecast_shas = {}
    for end in ENDS:
        source = collect.WORK / f'{end}-val.parquet'
        forecast_shas[end] = ev.sha(source)
        if forecast_shas[end] != json.loads(source.with_suffix('.json').read_text())['sha256']:
            raise ValueError('Archived forecast changed')
        original = keys.join(pl.read_parquet(source), on=ev.KEY, validate='1:1', maintain_order='left')
        for j, name in enumerate(RAW):
            if name.endswith(f'_{end}'):
                np.testing.assert_array_equal(actual[:, j], original[name.split('_')[0]].to_numpy())
    return dict(feeds=len(rows), candidates=len(pos), exact_logits=actual.size, forecast_shas=forecast_shas,
                keys_sha=array_digest(keys.to_numpy(), '<i8'), logits_sha=array_digest(actual, '<f4'))


def atomic_npz(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False) as h:
        tmp = Path(h.name)
    try:
        with tmp.open('wb') as h:
            np.savez(h, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def score_shard(shard, block, bank, graph10, models, resume=None):
    from . import compact

    if not np.array_equal(shard.size, block.shard.size) or not np.array_equal(shard.iid, block.shard.iid):
        raise ValueError('Compact block and native candidate keys differ')
    if (block.device.type != 'cpu' or graph10.shape != (len(shard.iid), DIM)
            or graph10.dtype != np.float16 or not np.isfinite(graph10).all()):
        raise ValueError('Expected row-aligned finite CPU float16 graph inputs')
    converter = compact.convert(blind(block), graph10)
    result = np.full((len(shard.iid), len(RAW)), np.nan, 'f4')
    ids = np.arange(len(shard))
    seen = 0
    rng = np.random.default_rng(99)
    for j, group in enumerate(train.batches(shard, ids, 64, rng, False)):
        rows = np.concatenate([np.arange(shard.offset[k], shard.offset[k] + shard.size[k]) for k in group])
        path = resume / f'{j:05d}.npz' if resume else None
        if path and path.exists():
            with np.load(path, allow_pickle=False) as checkpoint:
                np.testing.assert_array_equal(checkpoint['rows'], rows)
                values = checkpoint['scores']
        else:
            batch = converter(group, bank)
            np.testing.assert_array_equal(batch.candidate_row[batch.candidate_mask].numpy(), rows)
            values = score_batch(batch, models)
            if path:
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite member scores')
                atomic_npz(path, rows=rows, scores=values)
        if (np.isfinite(result[rows]).any() or values.dtype != np.float32 or values.shape != (len(rows), len(RAW))
                or not np.isfinite(values).all()):
            raise ValueError('Duplicate, missing, or stale member scores')
        result[rows] = values
        seen += len(rows)
        if (j + 1) % 8 == 0:
            print(f'Completed {j+1} batches, {seen}/{len(result)} candidate rows', flush=True)
    if not np.isfinite(result).all() or seen != len(result):
        raise ValueError('Incomplete score matrix')
    frame = pl.DataFrame(dict(feed_id=np.repeat(shard.feed, shard.size), item_id=shard.iid,
                              **{name: result[:, j] for j, name in enumerate(RAW)})).sort(ev.KEY)
    if frame.select(ev.KEY).is_duplicated().any():
        raise ValueError('Repeated canonical feed/item')
    feeds = frame['feed_id'].to_numpy()
    off = np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1, len(feeds)]
    if len(off) != len(shard) + 1:
        raise ValueError('Repeated feed across compact pockets')
    for end in ENDS:
        columns = {f'{state}{seed}': frame[f'{state}{seed}_{end}'].to_numpy() for state in STATES for seed in SEEDS}
        for state in STATES:
            values = study.raw_model(columns, state, 'pool', off)
            frame = frame.with_columns(pl.Series(f'{state}pool_{end}', values))
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    from . import compact

    started = time.monotonic()
    compact_path = WORK / 'compact.npz'
    input_sha = ev.sha(compact_path)
    input_card = json.loads(compact.RECEIPT.read_text())
    if (input_card['compact_sha'] != input_sha or input_card['labels_in_compact'] is not False
            or input_card['model_position_suppressed'] is not True):
        raise ValueError('Compact features differ from the blind packing receipt')
    with np.load(compact_path, allow_pickle=False) as archive:
        if set(archive.files) != {*compact.FEED, *compact.HIST, *compact.CAND, 'graph10', 'offset'}:
            raise ValueError('Unexpected fields in label-free compact model inputs')
    models, cards = load_members()
    shard, block, bank, graph10 = compact.prepared()
    if (len(shard), len(shard.iid)) != (input_card['feeds'], input_card['candidates']):
        raise ValueError('Candidate dimensions differ from the packing receipt')
    recipe = dict(compact_sha=input_sha, roster_sha=input_card['roster_sha'], compact_receipt_sha=ev.sha(compact.RECEIPT),
                  compact_source_sha=ev.sha(compact.__file__),
                  scorer_sha=ev.sha(__file__), checkpoint_sources=cards, forecast_receipt_shas=RECEIPTS,
                  graph_features_sha=array_digest(graph10,'<f2'), cpu_threads=args.threads, dtype='bf16',
                  torch_version=str(torch.__version__), native_batch_size=64, candidate_slots_limit=14000,
                  inference_domain=1, pool='arithmetic mean of two per-feed population z-scores, rounded to float32')
    run_id = digest(recipe)
    work = WORK / 'batches' / run_id
    work.mkdir(parents=True, exist_ok=True)
    report = WORK / 'score.json'
    output = WORK / 'scores.parquet'
    if report.exists() and output.exists():
        previous = json.loads(report.read_text())
        if previous['run_id'] != run_id or previous['scores_sha'] != ev.sha(output):
            raise ValueError('Existing scores have a different recipe or content')
        print('Verified existing complete forecast', previous['rows'], flush=True)
        return
    check = reference_parity(models)
    print(f'Scoring {len(shard)} complete feeds / {len(shard.iid)} candidates with eight members', flush=True)
    frame = score_shard(shard, block, bank, graph10, models, work)
    if ev.sha(compact_path) != input_sha:
        raise ValueError('Input archive changed during inference')
    with NamedTemporaryFile(dir=WORK, suffix='.parquet', delete=False) as h:
        tmp = Path(h.name)
    try:
        frame.write_parquet(tmp, compression='zstd')
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    keys_sha = array_digest(frame.select(ev.KEY).to_numpy(), '<i8')
    ev.write_report(report, dict(**recipe, run_id=run_id, rows=len(frame), feeds=len(shard), score_columns=frame.columns[2:],
                                 scores_sha=ev.sha(output), canonical_keys_int64_sha=keys_sha,
                                 official_forecast_parity=check, elapsed_seconds=time.monotonic()-started))
    print('Completed', len(frame), report, flush=True)


if __name__ == '__main__':
    main()
