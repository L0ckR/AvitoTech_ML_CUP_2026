"""Fixed candidate-density features derived from E125 CandDensity, before its LayerNorm."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from avito_ranker.data.flatten import read_feeds, read_flat, read_item_embeddings

from neural_prepare import write_json
from .release20 import CACHE, digest


NAMES = [*(f'e125_density_share_{i}' for i in range(4)), 'e125_density_soft', 'e125_density_category_share']


def check_feed(bank, idx, category, actual):
    vectors = bank[np.maximum(idx, 0)].astype('f8')
    vectors[idx < 0] = 0
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
    score = 5 * (vectors @ vectors.T)
    mask = ~np.eye(len(idx), dtype=bool)
    n = max(1, len(idx) - 1)
    shares = [(mask / (1 + np.exp(-score - bias))).sum(1) / n for bias in (-3, -2, -1, 0)]
    soft = np.log(np.maximum((np.exp(score) * mask).sum(1) / n, np.exp(-20)))
    same = ((category[:, None] == category) & mask).sum(1) / n
    np.testing.assert_allclose(actual, np.column_stack([*shares, soft, same]), atol=2e-6, rtol=2e-6)


@torch.inference_mode()
def generate(split, out, device):
    table = read_feeds(split)
    starts, sizes = (table[n].to_numpy() for n in ('cand_off', 'M'))
    ids = read_flat(split, 'cand_emb_idx')
    items = read_flat(split, 'cand_item_id')
    cats = read_flat(split, 'cand_category_id')
    bank = read_item_embeddings(split)
    if not (np.array_equal(starts, sizes.cumsum() - sizes) and sizes.sum() == len(ids) == len(items) == len(cats)):
        raise ValueError(f'Unexpected flat roster on {split}')
    emb = torch.from_numpy(np.array(bank, copy=True)).to(device)
    output = np.empty((len(ids), len(NAMES)), 'f4')
    order = np.argsort(sizes, kind='stable')
    for feeds in np.array_split(order, (len(order) + 63) // 64):
        size = sizes[feeds]
        width = int(size.max())
        column = np.arange(width)
        valid = column < size[:, None]
        rows = starts[feeds, None] + np.minimum(column, size[:, None] - 1)
        lookup = torch.from_numpy(ids[rows]).to(device)
        c = torch.from_numpy(cats[rows]).to(device)
        h = F.normalize(emb[lookup.clamp_min(0).long()].float(), dim=-1, eps=1e-6)
        h.masked_fill_((lookup < 0).unsqueeze(-1), 0)
        dot = 5 * torch.bmm(h, h.transpose(1, 2))
        keep = torch.from_numpy(valid).to(device)
        mask = keep[:, :, None] & keep[:, None, :] & ~torch.eye(width, dtype=torch.bool, device=device)[None]
        count = mask.sum(2).clamp_min(1)
        share = [((dot + b).sigmoid() * mask).sum(2) / count for b in (-3, -2, -1, 0)]
        soft = (torch.logsumexp(dot.masked_fill(~mask, -1e4), dim=2) - count.log()).clamp_min(-20)
        same = ((c[:, :, None] == c[:, None, :]) & mask).sum(2) / count
        block = torch.stack([*share, soft, same], dim=2).cpu().numpy()
        output[rows[valid]] = block[valid]
    if not np.isfinite(output).all():
        raise ValueError('Non-finite density')
    examples = np.unique(np.r_[order[0], order[len(order)//2], order[-1], 0, len(table)-1])
    for f in examples:
        sl = slice(starts[f], starts[f] + sizes[f])
        check_feed(bank, ids[sl], cats[sl], output[sl])
    frame = pl.DataFrame({'feed_id': np.repeat(table['feed_id'].to_numpy(), sizes), 'item_id': items})
    frame = frame.hstack(pl.DataFrame(output, schema=NAMES, orient='row'))
    file = out / (split + '.parquet')
    tmp = file.with_suffix('.partial')
    frame.write_parquet(tmp)
    tmp.replace(file)
    write_json(out / (split + '.json'), dict(feeds=len(table), rows=len(frame), features=NAMES,
                                             checked_numpy_feeds=len(examples), sha256=digest(file)))
    print(split, len(frame), file, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=CACHE / 'e125-density')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision('highest')
    for name in ('val', 'test'):
        generate(name, args.output, args.device)
