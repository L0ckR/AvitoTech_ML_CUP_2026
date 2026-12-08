"""Evaluate a fixed one-eighth weight for the packed seed-61 v9 and a within-feed permutation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .. import learn
from ..complement16 import check as previous
from ... import evaluate as ev, seed_pool
from ...weight_average import after_fullft


HERE = Path(__file__).resolve().parent
JOB = learn.ROOT / "v9-adam61-packed8-gpu"
WEIGHT = 1/8


def read(path):
    return json.loads(path.read_text())


def verified_native(job, end, keys, smoke):
    manifest = read(job/f"{end}-val.json")
    path = job/f"{end}-val.parquet"
    if manifest["split"] != "val" or manifest["rows"] != len(keys):
        raise ValueError("Split or row count differs from the native validation receipt")
    ck = job/f"{end}.pt"
    with ck.open("rb") as handle:
        if hashlib.file_digest(handle,"sha256").hexdigest() != manifest["ckpt_sha"]:
            raise ValueError("Wrong milestone checkpoint for this forecast")
        handle.seek(0)
        state = torch.load(handle,map_location="cpu",weights_only=True)
    recipe = state["recipe"]
    if state["index"] != end or state["step"] <= 0:
        raise ValueError("Native checkpoint does not match its requested source horizon")
    if not smoke and (recipe["seed"] != 61 or recipe.get("pack_width") != 8):
        raise ValueError("Published metrics require seed 61 and eight-shard packing; use --smoke for other jobs")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle,"sha256").hexdigest() != manifest["pred_sha"]:
            raise ValueError("Different validation prediction for this native receipt")
        handle.seek(0)
        raw = ev.keyed_scores(handle,keys)
    return raw, manifest, dict(seed=recipe["seed"],pack_width=recipe.get("pack_width"),step=state["step"])


def shuffled_z(scores, offsets):
    # Draw on the complete canonical val roster to reproduce the previous v9 permutation exactly.
    rng = np.random.Generator(np.random.PCG64(previous.SEED))
    result = np.empty_like(scores)
    fingerprint = hashlib.sha256()
    for start,stop in zip(offsets[:-1],offsets[1:]):
        perm = rng.permutation(stop-start)
        fingerprint.update(perm.astype("<i4").tobytes())
        result[start:stop] = scores[start+perm]
    if fingerprint.hexdigest() != previous.PERMUTATION_SHA:
        raise ValueError("Within-feed shuffled control no longer matches the fixed seed/roster")
    return result


def assess(job, end, smoke=False):
    job = Path(job).resolve()
    if end < 1:
        raise ValueError("A completed positive source-shard index is required")
    keys, off = seed_pool.canonical("val")
    with np.load(ev.DATA) as loaded:
        d = dict(loaded)
    raw, manifest, training = verified_native(job,end,keys,smoke)
    judge = ev.official_scorer()
    full = ev.assess(raw,d["f"],d["i"],d["y"],judge)["summary"]
    standalone = {"all":dict(feeds=int(full["groups"]),candidates=int(full["rows"]),ndcg=float(full["ndcg"]))}
    parent = ev.parent_validation(d,read(ev.kernel.HERE/"submission.json"))
    issued, external, keep, reference = after_fullft.fullft_external(keys,d,parent)
    lengths = np.diff(off)[external]
    ext_off = np.r_[0,lengths.cumsum()]
    base_z = ev.standardized(issued,ext_off)
    model_z = ev.standardized(raw,off)
    sham_z = shuffled_z(model_z,off)
    candidates = dict(issued=issued,v9=raw[keep],
                      blend=((1-WEIGHT)*base_z+WEIGHT*model_z[keep]).astype("f4"),
                      shuffled=((1-WEIGHT)*base_z+WEIGHT*sham_z[keep]).astype("f4"))
    f, i, y = (d[k][keep] for k in ("f","i","y"))
    waves = {}
    for name in ("early","late"):
        rows = np.repeat(d[name][external],lengths)
        ff,ii,yy = f[rows],i[rows],y[rows]
        scored = {key:ev.assess(val[rows],ff,ii,yy,judge) for key,val in candidates.items()}
        ndcg = {key:v["summary"]["ndcg"] for key,v in scored.items()}
        np.testing.assert_allclose(ndcg["issued"],reference["waves"][name]["candidate"],rtol=0,atol=1e-12)
        standalone[name] = dict(feeds=int(d[name].sum()),candidates=len(yy),ndcg=ndcg["v9"])
        waves[name] = dict(feeds=int(d[name].sum()),candidates=len(yy),ndcg=ndcg,
                           real_vs_issued=previous.summary(scored["blend"],scored["issued"],yy),
                           shuffled_vs_issued=previous.summary(scored["shuffled"],scored["issued"],yy),
                           real_vs_shuffled=previous.summary(scored["blend"],scored["shuffled"],yy))
    comparison = job/f"{end}-comparison.json"
    if comparison.is_file():
        native = read(comparison)
        if native["v9"] != manifest:
            raise ValueError("Existing standalone metrics refer to a different native forecast")
        for name,record in standalone.items():
            np.testing.assert_allclose(record["ndcg"],native["waves"][name]["native_v9"],rtol=0,atol=1e-12)
    return dict(job=str(job),end=end,**training,weight=WEIGHT,smoke=smoke,
                validation_data_sha=ev.DATA_SHA,canonical_val_rows=len(raw),canonical_val_feeds=len(off)-1,
                reference_submission_sha=after_fullft.ISSUED_FT,reference_forecast_shas=reference["inputs"],
                reference_source_sha=reference["source_file_sha"],native_checkpoint_sha=manifest["ckpt_sha"],
                native_prediction_sha=manifest["pred_sha"],permutation_seed=previous.SEED,
                permutation_sha=previous.PERMUTATION_SHA,standalone=standalone,waves=waves)


def publish(job, end):
    result = assess(job,end,smoke=False)
    path = HERE/f"metrics-{end}.json"
    payload = (json.dumps(result,indent=2,allow_nan=False)+"\n").encode()
    with NamedTemporaryFile(dir=HERE) as temp:
        temp.write(payload)
        temp.flush()
        try:
            os.link(temp.name,path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Existing metrics at {path} describe a different result")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--job",type=Path,default=JOB)
    cli.add_argument("--end",type=int,required=True,help="Native source-shard checkpoint index")
    cli.add_argument("--smoke",action="store_true",help="Evaluate any compatible saved job, stdout only")
    args = cli.parse_args()
    result = assess(args.job,args.end,smoke=True) if args.smoke else publish(args.job,args.end)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
