"""Score complete, unchanged native validation slates with a trained GRU checkpoint."""
import argparse
import fcntl
import json
import os

import numpy as np
import polars as pl
import torch

from . import worker as w


def run(end, device):
    job = w.CPUJOB if end == 0 else w.JOB
    with (job/f"{end}-score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return score(end, device)


@torch.inference_mode()
def score(end, device):
    smoke = end == 0
    if smoke != (device == 'cpu') or end not in (0, 128, 512):
        raise ValueError('Expected CPU smoke or one of the two full CUDA boundaries')
    cfg = w.setup(device)
    job = w.CPUJOB if smoke else w.JOB
    name = 'cpu' if smoke else str(end)
    ck, out, report = (job/f'{name}.pt', job/f'{name}-val.parquet', job/f'{name}-val.json')
    ckpt_sha = w.ev.sha(ck)
    if out.exists() and report.exists():
        past = json.loads(report.read_text())
        if past['ckpt_sha'] != ckpt_sha or past['pred_sha'] != w.ev.sha(out):
            raise ValueError('Forecast artifact differs from verified receipt')
        return past
    state = w.packed.load(ck)
    if state['recipe']['protocol_sha256'] != w.ev.sha(w.HERE/'protocol.md') or state['recipe']['seed'] != w.SEED:
        raise ValueError('Wrong source training protocol')
    model = w.ranker(trajectory=False).to(device).eval()
    model.load_state_dict(state['model'])
    del state
    bank = w.learn.train.vectors('val')
    tables = []
    feeds = 0
    parts = [0] if smoke else w.learn.train.parts('val')
    for part in parts:
        shard, ds = w.data.prepare('val', part, bank, device)
        scores = np.full(len(shard.iid), np.nan, 'f4')
        for logical in ds.batches(np.arange(len(shard)), shuffle=False):
            for ids in w.data.microbatches(ds, logical, cfg.micro_slots, cfg.micro_feeds):
                b = ds.gather(ids)
                b.pop('y', None)
                with w.amp(device):
                    x = model(b)
                mask = b['cmask']
                pos = b['ci'][mask].cpu().numpy()
                if np.isfinite(scores[pos]).any():
                    raise ValueError('Duplicate prediction')
                scores[pos] = x[mask].float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError('A real candidate is missing or nonfinite')
        tables.append(pl.DataFrame(dict(feed_id=np.repeat(shard.feed,shard.size), item_id=shard.iid, score=scores)))
        feeds += len(shard)
        del ds, shard
        if (part+1) % 8 == 0:
            print('scored native validation shards', part+1, flush=True)
    table = pl.concat(tables)
    if (feeds, len(table)) != ((218,18461) if smoke else (14423,1389971)) or table.select(w.ev.KEY).is_duplicated().any():
        raise ValueError('Incomplete or non-unique native validation keys')
    tmp = out.with_suffix('.partial.parquet')
    table.write_parquet(tmp)
    os.replace(tmp, out)
    proof = dict(index='cpu' if smoke else end, split='val', seed=w.SEED, ckpt_sha=ckpt_sha, pred_sha=w.ev.sha(out),
                 rows=len(table), feeds=feeds, candidates=len(table), protocol_sha256=w.ev.sha(w.HERE/'protocol.md'))
    w.ev.write_report(report, proof)
    print(proof, flush=True)
    return proof


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--end', type=int, required=True)
    cli.add_argument('--device', default='cuda')
    args = cli.parse_args()
    run(args.end, args.device)
