"""Score complete menus after restricting candidate attention to matched graphs."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ....position_permutation.refit import train as native
from ...production_budget_audit.forward.replay import layout
from neural_data import FeedData

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-competition-neighbors')
ARMS = ('near', 'within_a', 'within_b', 'global')
K = 8


def permute_vertices(items, category, seed):
    # Hash mixing only decides how to shuffle. Labels and raw row order are excluded.
    h = items.astype(np.uint64) ^ np.uint64(seed)
    h = (h ^ (h >> 16)) * np.uint64(0x45d9f3b)
    h = (h ^ (h >> 16)) * np.uint64(0x45d9f3b)
    h ^= h >> 16
    ordered = np.lexsort((items, h, category))
    bounds = np.flatnonzero(np.r_[True, np.diff(category[ordered]) != 0, True])
    result = np.arange(len(items))
    for left, right in zip(bounds[:-1], bounds[1:]):
        group = ordered[left:right]
        result[group] = np.roll(group, 1)
    return result


def neighbors(items, category, emb):
    n = len(items)
    known = category != 0
    match = (category[:, None] == category) & known[:, None]
    vec = emb.astype('f4')
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
    sim = vec @ vec.T
    np.fill_diagonal(sim, 2)
    # Lexicographic priority: self, same category, cosine, then stable item ID.
    priority = sim + 3 * match
    np.fill_diagonal(priority, 8)
    order = np.argsort(items)
    nearest = order[np.argsort(-priority[:, order], kind='stable', axis=1)[:, :min(K, n)]]
    result = [nearest]
    for c, salt in [(category, 74281), (category, 19121), (np.zeros(n, int), 74281)]:
        p = permute_vertices(items, c, salt)
        inv = np.argsort(p)
        result.append(inv[nearest[p]])
    density = ((sim >= 0.85) & match).sum(1) - known
    return result, density


def packed_graphs(data):
    sizes = np.diff(data.offsets)
    items = data.keys['item_id'].to_numpy()
    cats = data.category.numpy()
    vec = data.items.numpy()
    tables = [np.full((len(items), K), -1, dtype='i2') for _ in ARMS]
    density = np.empty(len(items), dtype='i2')
    for a, b in zip(data.offsets[:-1], data.offsets[1:]):
        cols, density[a:b] = neighbors(items[a:b], cats[a:b], vec[a:b])
        for dest, group in zip(tables, cols):
            dest[a:b, :group.shape[1]] = group
    assert np.all(density >= 0)
    return tables, density


def graph_mask(batch, graph, flats, lengths, nheads):
    device = batch['candidate_padding'].device
    b, n = batch['candidate_padding'].shape
    history = batch['history_padding'].shape[1] + 1
    length = history + n
    # Padded rows still see the buyer token, exactly as under the original mask.
    mask = torch.zeros((b, length, length), device=device, dtype=torch.bool)
    mask[:, :history, history:] = True
    mask[:, history:, history:] = True
    actual = graph[flats]
    rows = np.concatenate([np.arange(size) for size in lengths])
    groups = np.repeat(np.arange(b), lengths)
    row, col = np.nonzero(actual >= 0)
    index = tuple(torch.as_tensor(s, device=device) for s in
                  (groups[row], history + rows[row], history + actual[row, col].astype(np.int64)))
    mask[index] = False
    return mask.repeat_interleave(nheads, dim=0)


@torch.inference_mode()
def run(split, device):
    native.set_libraries(device)
    state = native.load_state(666)
    if split == 'val':
        data = native.prepare_validation(state)[0]
    else:
        root = Path('/tmp/avito-ml-cup-2026/neural-raw/test')
        data = FeedData(root, history_limit=256, features=native.FEATURES/split,
                        prior_table=native.PRIOR, feature_names=state['feature_names'])
    keys, order, archive, folds, _, checkpoints, waves = layout(data, split)
    dest = WORK/split
    dest.mkdir(exist_ok=True, parents=True)
    keys.write_parquet(dest/'keys.parquet')
    tables, density = packed_graphs(data)
    np.save(dest/'density.npy', density[order])
    np.save(dest/'category.npy', data.category.numpy()[order])
    scores = {k: np.empty(len(keys), 'f4') for k in ('native', *ARMS)}
    sizes = np.diff(data.offsets)
    hsize = np.diff(data.history_offsets)
    for g, ckpt in checkpoints.items():
        s = torch.load(ckpt, weights_only=True, map_location='cpu')
        data.set_normalization(s['normalization'])
        model = native.model_from(s, device).eval()
        heads = model.encoder.layers[0].self_attn.num_heads
        roster = np.flatnonzero(folds == g)
        roster = roster[np.lexsort((hsize[roster], hsize[roster]//16, sizes[roster]//16))]
        for start in range(0, len(roster), 14):
            pick = roster[start:start+14]
            rows = np.concatenate([np.arange(data.offsets[j], data.offsets[j+1]) for j in pick])
            batch = native.device_batch([data[int(j)] for j in pick], device)
            batch.pop('target', None)
            valid = ~batch['candidate_padding']
            scores['native'][rows] = model(batch)[valid].cpu().numpy()
            for name, table in zip(ARMS, tables):
                mask = graph_mask(batch, table, rows, sizes[pick], heads)
                def use_mask(module, args, kwargs):
                    return args, {**kwargs, 'mask': mask}
                hook = model.encoder.register_forward_pre_hook(use_mask, with_kwargs=True)
                try:
                    scores[name][rows] = model(batch)[valid].cpu().numpy()
                finally:
                    hook.remove()
        print('fold', g, len(roster), flush=True)
    unc = np.repeat(sizes <= K, sizes)[order]
    summary = {'rows': len(keys), 'feeds': len(data), 'unchanged_small_rows': int(unc.sum())}
    ref = archive['score'].to_numpy()
    for name, values in scores.items():
        v = values[order]
        assert np.isfinite(v).all()
        if unc.any():
            np.testing.assert_allclose(v[unc], scores['native'][order][unc], atol=6e-5, rtol=0)
        np.save(dest/(name+'.npy'), v)
    summary['native_archive_rmse'] = float(np.mean((scores['native'][order]-ref)**2)**.5)
    assert summary['native_archive_rmse'] < 1e-5
    (HERE/(split+'-forward.json')).write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default='val', choices=['val', 'test'])
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = parser.parse_args()
    run(args.split, args.device)
