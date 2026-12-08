"""Historical three-checkpoint adaptation, without selecting on either competition wave."""
import json
from pathlib import Path

import numpy as np
import torch

from ....graph_tokens_full import data as graph
from ....r02_tuning.run import setup
from .common import SEEDS, configure, digest, run_family

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-buyer-bagging-earlier')


def split(z):
    allowed = z['final_train']
    feed, time, user = (z['data'].feeds[k].to_numpy() for k in ('feed_id', 'timestamp', 'user_id'))
    cut = int(np.median(time[allowed]))
    earlier, held = allowed[time[allowed] <= cut], allowed[time[allowed] > cut]
    fit = earlier[~np.isin(user[earlier], np.unique(user[held][user[held] > 0]))]
    known = json.loads((graph.HERE/'half-results.json').read_text())['split']
    assert time[fit].max() < time[held].min() and (len(fit), len(held)) == (3769, 3756)
    assert digest(feed[fit]) == known['training_ids_sha256']
    assert digest(feed[held]) == known['hold_ids_sha256']
    return fit, held


def main():
    configure()
    z = setup()
    fit, held = split(z)
    for seed in SEEDS:
        if (WORK/f'seed-{seed}.npz').exists() and (WORK/f'seed-{seed}.json').exists():
            continue
        state = torch.load(graph.ANCHOR.parent.parent/f'seed-{seed}/pretrained.pt', weights_only=True, map_location='cpu')
        run_family(z, state, seed, fit, held, WORK)
    from .evaluate import evaluate
    evaluate(z,fit,held)
if __name__=='__main__':main()
