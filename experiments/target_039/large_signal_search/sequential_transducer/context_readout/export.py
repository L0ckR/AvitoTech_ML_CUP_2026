"""Export the history contribution to candidate states under real and matched donor histories."""
import argparse
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ..adapt import Combined, KEYS, atomic_json, digest
from ..batches import GPUBlock
from ..data import ROOT
from ..model import Ranker, WIDTH, inputs, normalized
from ..train import ARMS, load_bank


def past_donors(s):
    """Read only pre-impression fields. Update the donor pool after each timestamp group."""
    history_bin = np.searchsorted([4, 16, 32, 64, 96, 128], s.hlen)
    length_bin = np.searchsorted([50, 119], s.size)
    order = np.lexsort((s.feed, s.timestamp))
    groups = np.split(order, np.flatnonzero(np.diff(s.timestamp[order])) + 1)
    recent = defaultdict(lambda: deque(maxlen=4))
    donors = np.full(len(s), -1, dtype=np.int64)
    level = np.full(len(s), -1, dtype=np.int8)

    def strata(i):
        h, c, n = int(history_bin[i]), int(s.hcat[i, 0]), int(length_bin[i])
        return (h, c, n), (h, c), (h,), ()

    for group in groups:
        available = [i for i in group if s.uid[i] > 0 and s.hlen[i] > 0]
        for i in available:
            for depth, key in enumerate(strata(i)):
                match = next((j for j in reversed(recent[key]) if s.uid[j] != s.uid[i]), None)
                if match is not None:
                    donors[i], level[i] = match, depth
                    break
        for i in available:
            for key in strata(i):
                # Keep the latest observation of each of four distinct buyers.
                entries = recent[key]
                previous = next((j for j in entries if s.uid[j] == s.uid[i]), None)
                if previous is not None:
                    entries.remove(previous)
                entries.append(i)
    keep = np.flatnonzero(donors >= 0)
    assert np.all(s.timestamp[donors[keep]] < s.timestamp[keep])
    assert np.all(s.uid[donors[keep]] != s.uid[keep])
    return donors, level


def donor_inputs(features, block, bank, ids):
    ix = torch.as_tensor(ids.clip(min=0), device=bank.device)
    histories = {k: block.tensors[k][ix] for k in block.histories}
    idx = histories['hidx']
    raw = bank[idx.clamp_min(0).long()].masked_fill((idx < 0).unsqueeze(-1), 0)
    history, _ = normalized(raw)
    observed = block.slots[:idx.shape[1]][None, :] < block.tensors['hlen'][ix, None]
    return dict(features, history=history.flip((1,)), valid=observed.flip((1,)),
                hidx=idx.flip((1,)), hcat=histories['hcat'].long().clamp(0, 63).flip((1,)),
                htype=histories['htype'].long().clamp(0, 15).flip((1,)),
                hsource=histories['hsource'].long().clamp(0, 40).flip((1,)))


@torch.inference_mode()
def export(shards, seed, split):
    s = Combined(split)
    folder = ROOT / ('contexts' if split == 'val' else 'test-contexts') / str(shards)
    folder.mkdir(exist_ok=True, parents=True)
    canonical = np.lexsort((s.iid, np.repeat(s.feed, s.size)))
    inverse = np.argsort(canonical)
    keys = s.sorted_keys.select(KEYS)
    keys_path = folder / 'keys.parquet'
    keys.write_parquet(keys_path.with_suffix('.partial'))
    keys_path.with_suffix('.partial').replace(keys_path)
    donors, level = past_donors(s)
    from neural_train import FIT_END, TUNE_END
    timebin = np.searchsorted([FIT_END, TUNE_END], s.timestamp)
    coverage = {str(k): dict(feeds=int((timebin == k).sum()), levels={
        str(l): int(((timebin == k) & (level == l)).sum()) for l in range(-1, 4)
    }) for k in np.unique(timebin)}
    models, arrays, ckpt = {}, {}, {}
    captured = {}
    for arm in ARMS:
        weight = ROOT / 'weights' / str(shards) / f'{arm}-{seed}-source.pt'
        ckpt[arm] = digest(weight)
        models[arm] = Ranker(arm).to('cuda').eval()
        models[arm].load_state_dict(torch.load(weight, weights_only=True, map_location='cuda'))

        def grab(module, args, name=arm):
            captured[name] = args[0][..., :WIDTH].float()
        models[arm].score.register_forward_pre_hook(grab)
    for arm in (*ARMS, 'owner_sham'):
        file = folder / f'{arm}-{seed}.partial'
        arrays[arm] = np.lib.format.open_memmap(file, mode='w+', dtype='float16',
                                                shape=(len(s.iid), WIDTH))
    bank = load_bank(split, 'cuda')
    block = GPUBlock(s, 'cuda')
    check = np.full(len(s.iid), np.nan, dtype=np.float32)
    order = np.lexsort((s.size, s.hlen.astype('i4') // 32, s.size // 16))
    for offset in range(0, len(order), 64):
        ids = order[offset:offset+64]
        batch = block.batch(ids)
        width = batch['pad'].shape[1]
        mask = np.arange(width)[None, :] < s.size[ids, None]
        rows = inverse[(s.offset[ids, None] + np.arange(width)[None, :])[mask]]
        eligible = torch.as_tensor(donors[ids] >= 0, device='cuda')
        valid = ~batch['pad']
        with torch.autocast('cuda', dtype=torch.bfloat16):
            d = inputs(batch, bank)
            empty = dict(d, valid=torch.zeros_like(d['valid']))
            for arm, model in models.items():
                model(empty)
                base = captured.pop(arm)
                score, _ = model(d)
                delta = (captured.pop(arm) - base) * eligible[:, None, None]
                arrays[arm][rows] = delta[valid].half().cpu().numpy()
                if arm == 'hstu':
                    check[rows] = score[valid].cpu().numpy()
                    model(donor_inputs(d, block, bank, donors[ids]))
                    delta = (captured.pop(arm) - base) * eligible[:, None, None]
                    arrays['owner_sham'][rows] = delta[valid].half().cpu().numpy()
    assert np.isfinite(check).all()
    prediction = ROOT / 'predictions' / (str(shards) if shards != 512 else '') / f'hstu-{seed}-source.parquet'
    logit_max_error = None
    if split == 'val':
        stored = pl.read_parquet(prediction)
        assert stored.select(KEYS).equals(keys)
        logit_max_error = float(np.max(np.abs(check-stored['score'].to_numpy())))
        assert logit_max_error <= .03125, logit_max_error
    outputs = {}
    for arm, array in arrays.items():
        assert all(np.isfinite(array[k:k+16384]).all() for k in range(0,len(array),16384))
        array.flush()
        path = folder / f'{arm}-{seed}.npy'
        path.with_suffix('.partial').replace(path)
        outputs[arm] = digest(path)
    audit = dict(split=split, shards=shards, seed=seed, rows=len(s.iid), coverage=coverage,
                 source_checkpoint_sha256=ckpt, source_logits_max_error=logit_max_error,
                 keys_sha256=digest(keys_path), output_sha256=outputs)
    atomic_json(Path(__file__).parent / f'export-{split}-{shards}-{seed}.json', audit)
    print(audit, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shards', type=int, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split', default='val', choices=('val','test'))
    opts = parser.parse_args()
    export(opts.shards, opts.seed, opts.split)
