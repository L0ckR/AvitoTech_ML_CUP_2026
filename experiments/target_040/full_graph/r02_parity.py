"""Verify CPU inference provenance and quantify its rank differences from the previous GPU validation."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from neural_prepare import write_json
from .. import validation
from ..swing.measure import ndcg, offsets
from . import pool


def run():
    folder = Path(".cache/target040/graph-pool")
    notes = {}
    for split in ("val","test"):
        src = folder/f"r02-{split}.parquet"
        notes[split] = json.loads(src.with_suffix(".json").read_text())
        if pool.digest(src) != notes[split]["score_sha256"]:
            raise ValueError("CPU r02 prediction hash mismatch")
    gpu = json.loads((Path(__file__).resolve().parents[1]/"warm_adaptation/results.json").read_text())
    sources = {seed:r["source_sha256"] for seed,r in gpu["runs"].items()}
    if any(n["source_checkpoint_sha256"] != sources for n in notes.values()) or notes["val"]["prior_sha256"] != notes["test"]["prior_sha256"]:
        raise ValueError("Source checkpoint or item prior mismatch")
    if pool.digest(pool.DEFAULT_R02) != gpu["prediction_sha256"]:
        raise ValueError("Validation predictions differ from the source receipt")
    frame = pl.read_parquet(pool.DEFAULT_R02,columns=[*pool.KEYS,"pretrained","target"]).sort(pool.KEYS)
    frame = pool.join_exact(frame, folder/"r02-val.parquet","score","cpu")
    f,y,g,c = [frame[n].to_numpy() for n in ("feed_id","target","pretrained","cpu")]
    starts,sizes = offsets(f)
    n_gpu,n_cpu = ndcg(f,y,g),ndcg(f,y,c)
    row = np.arange(len(f))
    def top(scores):
        maximum = np.repeat(np.maximum.reduceat(scores,starts),sizes)
        return np.minimum.reduceat(np.where(scores==maximum,row,len(row)),starts)
    raw = Path(".cache/target040/raw/competition")
    times = pl.read_parquet(sorted((raw/"val/impressions").glob("part-*.parquet")),
                            columns=["feed_id","timestamp"]).sort("feed_id")
    if not np.array_equal(f[starts],times["feed_id"].to_numpy()):
        raise ValueError("Reference feed chronology differs")
    ts = times["timestamp"].to_numpy()
    waves = {}
    best_gpu,best_cpu = top(g),top(c)
    for name,mask in (("all",np.ones(len(ts),bool)),("early",(ts>validation.FIT_END)&(ts<=validation.TUNE_END)),
                      ("late",ts>validation.TUNE_END)):
        waves[name] = dict(feeds=int(mask.sum()),cpu=float(n_cpu[mask].mean()),gpu=float(n_gpu[mask].mean()),
                           delta=float((n_cpu[mask]-n_gpu[mask]).mean()),changed_top=int(((best_gpu!=best_cpu)&mask).sum()))
    result = dict(cpu_receipts=notes, gpu_val_sha=gpu["prediction_sha256"],
                  max_absolute_logit_difference=float(np.max(np.abs(g-c))),
                  mean_absolute_logit_difference=float(np.abs(g-c).mean()), waves=waves)
    write_json(Path(__file__).resolve().parent/"r02-parity.json",result)
    print(waves,flush=True)


if __name__=="__main__":
    run()
