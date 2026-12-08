"""Extract the second independently pretrained view with pinned candidate order."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.observation_model.neural_cache import load_data
from experiments.target_039.frozen_readout.measure import ANCHOR, FEATURES, VAL
from neural_data import collate_feeds
from neural_model import HistoryRanker


SEED42 = ANCHOR.parent.parent / 'seed-42/pretrained.pt'
BATCH = 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=range(1, 8), default=5)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    state = torch.load(SEED42, weights_only=True, map_location='cpu')
    anchor = torch.load(ANCHOR, weights_only=True, map_location='cpu')
    if state['epoch'] != 0 or any(anchor[k] != state[k] for k in ('model_params','feature_names','normalization')):
        raise ValueError('Independent full checkpoints do not share the expected architecture or normalization')
    model = HistoryRanker(**state['model_params']).eval()
    model.load_state_dict(state['state_dict'], strict=True)
    data = load_data(VAL, FEATURES, state)
    N=len(data.keys)
    if len(data)!=14423 or N!=1389971 or data.positions is not None:
        raise ValueError('R candidate key universe changed')
    raw = np.full(N, np.nan, dtype=np.float32)
    features = np.lib.format.open_memmap(output/'seed42-hidden.npy',mode='w+',dtype=np.float32,shape=(N,128))
    sizes = np.diff(data.offsets)
    ages = np.diff(data.history_offsets)
    indices = np.lexsort((ages,sizes,ages//32))
    seen=[]
    def capture(_layer,args):
        seen.append(args[0])
    hook=model.head[-1].register_forward_pre_hook(capture)
    try:
        with torch.inference_mode():
            for i in range(0,len(data),BATCH):
                part=indices[i:i+BATCH]
                batch=collate_feeds([data[int(k)] for k in part])
                rows=np.concatenate([np.arange(data.offsets[k],data.offsets[k+1]) for k in part])
                valid=~batch['candidate_padding']
                logits=model(batch)
                raw[rows]=logits[valid].cpu().numpy()
                if len(seen)!=1:
                    raise ValueError('Expected one candidate readout call')
                features[rows]=seen.pop()[valid].cpu().numpy()
                if i and i%2048==0:
                    print(json.dumps({'stage':'seed42','feeds':i,'seconds':time.monotonic()-started}),flush=True)
    finally:
        hook.remove()
    if not np.isfinite(raw).all():
        raise ValueError('Incomplete seed42 logits')
    features.flush()
    rows=data.keys.with_columns(pl.Series('target',data.targets.numpy(),dtype=pl.Int8),pl.Series('raw',raw))
    rows.write_parquet(output/'seed42-keys.parquet',compression='zstd')
    report={'state':'ready','width':128,'feeds':len(data),'candidates':N,'checkpoint_sha256':digest(SEED42),
            'epoch':state['epoch'],'keys_sha256':digest(output/'seed42-keys.parquet'),
            'hidden_sha256':digest(output/'seed42-hidden.npy'),'elapsed_s':time.monotonic()-started}
    (output/'seed42-manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'stage':'complete',**report}),flush=True)


if __name__=='__main__':
    main()
