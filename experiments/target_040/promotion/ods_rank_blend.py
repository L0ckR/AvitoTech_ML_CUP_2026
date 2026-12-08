"""Combine two ODS-scored files and independently replay their integer rank votes."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import blend_rank_predictions, write_submission
from neural_prepare import write_json
from ..full_graph import pool
from ..swing.measure import offsets
from ..swing.replacement import INCUMBENT, PUBLIC


ROOT = Path(__file__).resolve().parents[1]/"full_graph"
RAW = Path(".cache/target040/raw/competition")


def run(best_neural=False):
    if best_neural:
        records = (ROOT/"public-mixture-graph512-student64.json",Path(__file__).with_name("public-ods-rank-blend-75-25.json"))
        labels,votes = ("neural","public_best"),(1,1)
        name,proof = "submission-blend-publicbest50-neural50.parquet","ods-rank-blend-best50-neural50.json"
    else:
        records = (PUBLIC,ROOT/"public-lambdamart-testmix-graph512-student64.json")
        labels,votes = ("swa512","lambdamart"),(1,3)
        name,proof = "submission-blend-lambdamart75-swa51225.parquet","ods-rank-blend-75-25.json"
    parents = [json.loads(p.read_text()) for p in records]
    paths = [ROOT/p["filename"] for p in parents]
    if not best_neural:
        paths[0] = INCUMBENT
    for path,info in zip(paths,parents,strict=True):
        if pool.digest(path) != info["local_sha256"] or info["local_sha256"] != info["downloaded_ods_sha256"]:
            raise ValueError("A blend parent differs from the file ODS scored")
    old,new = map(pl.read_parquet,paths)
    blend = blend_rank_predictions(old,new,votes[1]/sum(votes))
    dest = ROOT/name
    tmp = dest.with_suffix(".partial")
    write_submission(blend,RAW/"sample_submission.parquet",tmp)
    frame = pl.read_parquet(tmp)
    keys = frame.select(pool.KEYS)
    template = pl.read_parquet(RAW/"sample_submission.parquet",columns=pool.KEYS)
    if (not keys.equals(template) or len(keys)!=2904806 or keys.is_duplicated().any() or
            frame.schema!={"feed_id":pl.Int32,"item_id":pl.Int32,"score":pl.Float32} or not frame["score"].is_finite().all()):
        raise ValueError("The saved blend does not match the full official template")
    frame = frame.sort(pool.KEYS).join(old.rename({"score":labels[0]}),on=pool.KEYS,validate="1:1",maintain_order="left")
    frame = frame.join(new.rename({"score":labels[1]}),on=pool.KEYS,validate="1:1",maintain_order="left")
    f,item = [frame[k].to_numpy() for k in pool.KEYS]
    start,size = offsets(f)
    if len(start)!=28595 or len(f)!=len(template):
        raise ValueError("Incomplete evaluation roster")
    positions = np.arange(len(f))-np.repeat(start,size)+1

    def ordinal(order):
        result = np.empty(len(f),np.int32)
        result[order] = positions
        return result

    ranks = {k:ordinal(np.lexsort((-item,frame[k].to_numpy(),f))) for k in labels}
    summed = votes[0]*ranks[labels[0]]+votes[1]*ranks[labels[1]]
    expected = ordinal(np.lexsort((-item,frame[labels[1]].to_numpy(),summed,f)))
    np.testing.assert_array_equal(frame["score"].to_numpy(),expected)
    maximum = np.repeat(size,size)
    diff = {}
    for k,rank in ranks.items():
        diff[k] = dict(first_changed=int(np.count_nonzero((expected==maximum)&(rank!=maximum))),
                       any_rank_changed=int(np.count_nonzero(np.maximum.reduceat(expected!=rank,start))),
                       mean_top10_overlap=float(np.mean(np.add.reduceat((expected>maximum-10)&(rank>maximum-10),start)/np.minimum(10,size))))
    tmp.replace(dest)
    report = dict(file=dest.name,sha256=pool.digest(dest),weights={k:w/sum(votes) for k,w in zip(labels,votes,strict=True)},
                  parents=[dict(file=x["filename"],sha256=x["local_sha256"],public_ndcg=x["public_ndcg"]) for x in parents],
                  rows=len(f),feeds=len(size),test_differences=diff,integer_rank_replay=True,template_order_verified=True,
                  local_ndcg=None,public_ndcg=None,
                  evaluation="Candidate-level validation scores of the issued SWA512 file are unavailable.")
    write_json(Path(__file__).with_name(proof),report)
    print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best-neural",action="store_true",help="Blend the public incumbent with the scored neural submission equally")
    run(parser.parse_args().best_neural)
