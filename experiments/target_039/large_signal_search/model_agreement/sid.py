"""Export the frozen, pre-adaptation SID checkpoint on all chronological split rows."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[4]
sys.path.extend(str(ROOT / f) for f in ("research/semantic_ids_20261118","experiments/sid_next_item","experiments/sid_pilot_20261118"))
from pretrain import NextSIDRanker
from sid_data import load_assets, sid_collate, wrap_sid_data
from experiments.target_039.observation_model.neural_cache import load_data

WORK = Path("/tmp/avito-model-agreement")
MODELS = Path("/tmp/avito-fulltrain/sid-next-results/sid-next/runs/behavioral")
PREP = Path("/tmp/avito-ml-cup-2026")
ASSET = ROOT / "experiments/sid_pilot_20261118/sid_assets.npz"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@torch.inference_mode()
def run(split, device):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    raw = Path("/tmp/avito-model-plan/real_val") if split=="val" else PREP / "neural-raw/test"
    models = []
    meta = {}
    for seed in (42,666):
        p = MODELS / f"seed-{seed}" / "warm.pt"
        ck = torch.load(p,map_location="cpu",weights_only=True)
        assert ck["epoch"] == 0 and ck["arm"]=="behavioral" and ck["asset_sha256"] == sha(ASSET)
        m = NextSIDRanker(**ck["model_params"])
        m.load_state_dict(ck["state_dict"])
        models.append(m.to(device).eval())
        meta[seed] = sha(p)
    files = sorted((raw / "impressions").glob("*.parquet"))
    ds = load_data(raw, PREP / "prep-r01-output/features" / split, ck, files)
    ds = wrap_sid_data(ds, "semantic", load_assets(ASSET), files)
    indices = np.argsort(np.diff(ds.offsets) + np.diff(ds.history_offsets), kind="stable")
    values = []
    for batch in DataLoader(Subset(ds, indices.tolist()), batch_size=24, collate_fn=sid_collate):
        batch = {k:v.to(device) for k,v in batch.items()}
        scores = sum(m(batch).double() for m in models) / len(models)
        values.append(scores[~batch["candidate_padding"]].float().cpu().numpy())
    rows = np.concatenate([np.arange(ds.offsets[g],ds.offsets[g+1]) for g in indices])
    tab = ds.keys[rows].with_columns(pl.Series("sid_warm", np.concatenate(values))).sort("feed_id","item_id")
    dest=WORK / f"sid-warm-{split}.parquet"
    tab.write_parquet(dest)
    receipt={"split":split,"checkpoints":meta,"rows":len(tab),"sha256":sha(dest)}
    (WORK / f"sid-warm-{split}.json").write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=("val","test","both"))
    p.add_argument("--device",default="cpu")
    args = p.parse_args()
    for split in (("val","test") if args.split=="both" else (args.split,)):
        run(split,args.device)
