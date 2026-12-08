"""Time the optional lossless cache and verify exact training tensors and CPU logits."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from . import context_cache, data, learn
from .. import evaluate as ev, train


@torch.inference_mode()
def verify(shard, ds, net, ref):
    values=ds.xt.numpy()
    if values.dtype!=np.float16 or values.shape!=(ref["rows"],28):
        raise ValueError("Wrong v9 model input layout")
    assert learn.digest(values[:,8:])==ref["ctx_sha"] and learn.digest(values)==ref["input_sha"]
    find={int(f):k for k,f in enumerate(shard.feed)}
    batch=ds.gather(np.array([find[f] for f in ref["sample_feed_ids"]]))
    batch.pop("y",None)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        scores=net(batch)[batch["cmask"]].float().numpy()
    assert len(scores)==ref["sample_candidate_count"] and learn.digest(scores)==ref["sample_pred_sha"]


def run(root):
    oracle=json.loads((learn.HERE/"context-uncached-oracle.json").read_text())
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=learn.source_model().eval()
    learn.cpu_heads(model,"cpu")
    checkpoint=learn.ROOT/"v9-cpu-two23/2.pt"
    assert ev.sha(checkpoint)==oracle["model_weights_sha256"]
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
    rows=[]
    bank=train.vectors("train")
    for j,ref in enumerate(oracle["parts"]):
        part=ref["part"]
        path=context_cache.path(root,"train",part)
        if not path.exists():
            data.stage_context("train",part,bank,root)
        record=dict(part=part, rows=ref["rows"], file_bytes=path.stat().st_size,
                    file_sha=ev.sha(path), ctx_sha=ref["ctx_sha"], input_sha=ref["input_sha"],
                    cpu_forecast_sha=ref["sample_pred_sha"], cpu_forecast_rows=ref["sample_candidate_count"],
                    preparations={})
        modes=(True,False,True) if j%2==0 else (False,True,True)
        for cached in modes:
            reads=[]
            old_read=context_cache.read
            def timed(*args):
                started=monotonic()
                result=old_read(*args)
                reads.append(monotonic()-started)
                return result
            with patch.object(context_cache,"read",timed):
                start=monotonic()
                sh,ds=data.prepare("train",part,bank,"cpu",context_root=root if cached else None)
                elapsed=monotonic()-start
            if len(reads)!=int(cached):
                raise ValueError("Cache read failed or original path used cached context")
            verify(sh,ds,model,ref)
            mode="with_cache" if cached else "original"
            record["preparations"].setdefault(mode,[]).append(dict(seconds=elapsed,read_seconds=sum(reads)))
            del sh,ds
        print(part,record["preparations"],flush=True)
        rows.append(record)
    bytes_per_row=sum(r["file_bytes"] for r in rows)/sum(r["rows"] for r in rows)
    corpus=json.loads((learn.HERE.parent/"train_collab/full.json").read_text())
    mean_prepare={k:mean(t["seconds"] for r in rows for t in r["preparations"][k]) for k in ("original","with_cache")}
    mean_read=mean(t["read_seconds"] for r in rows for t in r["preparations"]["with_cache"])
    result=dict(device="cpu",numba_threads=2,torch_threads=2,parts=rows,
                sample_method="Fixed pilot 264/335 plus 5th/95th percentiles by native row count (319/233).",
                reference_sha=ev.sha(learn.HERE/"context-uncached-oracle.json"), checkpoint_sha=ev.sha(checkpoint),
                physical_cache_bytes=sum(r["file_bytes"] for r in rows),bytes_per_row=bytes_per_row,
                corpus_rows=corpus["rows"],estimated_full_GiB=bytes_per_row*corpus["rows"]/2**30,
                estimated_full_GiB_minmax=[fn(r["file_bytes"]/r["rows"] for r in rows)*corpus["rows"]/2**30
                                           for fn in (min,max)],
                read_seconds=mean_read,mean_prepare_seconds=mean_prepare,
                warm_prepare_speedup=mean_prepare["original"]/mean_prepare["with_cache"],
                validation="All native model inputs (28 x float16) and all CPU logits for the fixed 3 feeds/shard are bit-identical to the archived pre-cache trainer.")
    ev.write_report(learn.HERE/"context-cache-results.json",result)
    print(result["estimated_full_GiB"],result["mean_prepare_seconds"],result["read_seconds"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    run(cli.parse_args().root)
