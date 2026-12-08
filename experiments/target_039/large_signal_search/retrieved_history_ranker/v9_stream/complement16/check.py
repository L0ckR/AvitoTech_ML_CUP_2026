"""Test a predeclared one-eighth v9 overlay on the registered step-200 release, on CPU."""
from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ... import evaluate as ev
from ...weight_average.transport.check import validation_scores

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parents[1]/"weight_average"
RUN = Path("/tmp/avito-retrieved-history-ranker/v9-stream/v9-adam23-gpu")
ISSUED_SHA = "6aa75ab66ca63fda80141421630e49574da26c446095021bb53d87ac7d5ef429"
SEED = 20261121
WEIGHT = 1/8
STEPS = (16, 128, 512, 1024, 2560, 5120)
PERMUTATION_SHA = "42b68a6c43b51d5a1a4fe1cf93b4ce1fc91ba94b5c7d73fd91a734103fea4df8"


def summary(new, ref, y):
    pair = ev.compare(new,ref,y)
    np.testing.assert_allclose(new["summary"]["ndcg"]-ref["summary"]["ndcg"],pair["delta"],rtol=0,atol=1e-12)
    return {k:pair[k] for k in ("delta","top1_helped","top1_hurt","top1_changed","feeds_helped","feeds_hurt")}


def main(step=16):
    if step not in STEPS:
        raise ValueError(f"Unexpected v9 milestone {step}")
    endpoint = json.loads((WEIGHTS/"endpoint-200.json").read_text())
    independent = json.loads((WEIGHTS/"transport/step-200-test-verified.json").read_text())
    if (ev.sha(Path(endpoint["release"]["path"])) != ISSUED_SHA or endpoint["release"]["sha256"] != ISSUED_SHA
            or independent["files_sha256"]["submission"] != ISSUED_SHA or ev.sha(ev.DATA) != ev.DATA_SHA):
        raise ValueError("Expected the previously verified issued 200 release and validation")
    manifest = json.loads((RUN/f"{step}-val.json").read_text())
    path = RUN/f"{step}-val.parquet"
    if manifest["pred_sha"] != ev.sha(path) or manifest["ckpt_sha"] != ev.sha(RUN/f"{step}.pt") or manifest["split"] != "val":
        raise ValueError(f"The native {step}-shard forecast differs from its receipt")
    native_result = json.loads((RUN/f"{step}-comparison.json").read_text())
    if native_result["v9"] != manifest:
        raise ValueError("The standalone metrics describe a different forecast")
    with np.load(ev.DATA) as packed:
        d = dict(packed)
    ev.validate_groups(d)
    f,i,y,off = (d[k] for k in ("f","i","y","off"))
    keys = pl.DataFrame(dict(feed_id=f,item_id=i))
    exact, _, parent_report = validation_scores(d)
    raw = ev.keyed_scores(path, keys)
    zbase, zv9 = (ev.standardized(scores,off) for scores in (exact,raw))
    rng = np.random.Generator(np.random.PCG64(SEED))
    shuffled = np.empty_like(zv9)
    sha = sha256()
    for lo, hi in zip(off[:-1],off[1:],strict=True):
        perm = rng.permutation(hi-lo)
        sha.update(perm.astype("<i4").tobytes())
        shuffled[lo:hi] = zv9[lo+perm]
    if sha.hexdigest() != PERMUTATION_SHA:
        raise ValueError("Control permutation differs from step 16")
    real = ((1-WEIGHT)*zbase+WEIGHT*zv9).astype("f4")
    null = ((1-WEIGHT)*zbase+WEIGHT*shuffled).astype("f4")
    judge = ev.official_scorer()
    waves = {}
    for name, n in ev.GROUPS.items():
        mask = np.repeat(d[name],np.diff(off))
        ff,ii,yy = f[mask],i[mask],y[mask]
        out = {k:ev.assess(v[mask],ff,ii,yy,judge) for k,v in dict(issued200=exact,v9=raw,blend=real,shuffled=null).items()}
        nd = {k:r["summary"]["ndcg"] for k,r in out.items()}
        np.testing.assert_allclose(nd["issued200"],parent_report["waves"][name]["scores"]["lastpool"],rtol=0,atol=1e-12)
        np.testing.assert_allclose(nd["v9"],native_result["waves"][name]["native_v9"],rtol=0,atol=1e-12)
        waves[name] = dict(feeds=n, candidates=len(ff), ndcg=nd, real_vs_issued=summary(out["blend"],out["issued200"],yy),
                           shuffled_vs_issued=summary(out["shuffled"],out["issued200"],yy),
                           real_vs_shuffled=summary(out["blend"],out["shuffled"],yy))
    result = dict(protocol_sha=ev.sha(HERE/"protocol.md"),validation_data_sha=ev.DATA_SHA,
                  issued200_sha=ISSUED_SHA, issued200_validation_input_sha=parent_report["input_sha"],
                  native_checkpoint_sha=manifest["ckpt_sha"], native_prediction_sha=manifest["pred_sha"],
                  weight=WEIGHT, seed=SEED, permutation_sha=sha.hexdigest(), candidate_keys_checked=len(keys), waves=waves)
    path = HERE/"results.json" if step == 16 else HERE/f"results-{step}.json"
    if step != 16:
        recipe = HERE/"continuation.md" if step<=512 else HERE.parent/"full-epochs.md"
        result.update(step=step, continuation_protocol_sha=ev.sha(recipe))
    serialized = (json.dumps(result,indent=2,allow_nan=False)+"\n").encode()
    if path.exists() and serialized != path.read_bytes():
        raise ValueError("Frozen inputs or measurements changed")
    if not path.exists():
        ev.write_report(path,result)
    for name,row in waves.items():
        print(name,row["ndcg"],row["real_vs_issued"],row["shuffled_vs_issued"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--step",type=int,choices=STEPS,default=16)
    main(cli.parse_args().step)
