"""Collect the fixed two-shard CPU run, official validation and both implementation checks."""
import argparse
import json
from statistics import mean

from . import learn
from .. import evaluate as ev


def run(name):
    folder=learn.ROOT/name
    report=json.loads((folder/"progress.json").read_text())
    val=json.loads((folder/"2-comparison.json").read_text())
    replay=json.loads((learn.HERE/"pilot-replay.json").read_text())
    resume=json.loads((learn.HERE/"resume-replay.json").read_text())
    records=report["records"]
    weights=ev.sha(folder/"2.pt")
    if (weights!=val["v9"]["ckpt_sha"] or weights!=replay["snapshot_sha"] or
        resume["terminal_sha"]!=ev.sha(folder/"resume.pt") or [r["part"] for r in records]!=[264,335]):
        raise ValueError("Mismatch between training, scoring or replay receipts")
    r=report["recipe"]
    warm_s=mean(s["train_seconds"] for s in records)+records[1]["prepare_seconds"]
    result=dict(own_random_init=True,device="cpu",threads=2,checkpoint_sha=weights,recipe=r,processed=records,
                total_feeds=sum(s["feeds"] for s in records),total_rows=sum(s["candidates"] for s in records),
                total_updates=report["step"],updates_per_full_epoch=r["updates_per_epoch"],
                total_microbatches=sum(s["microbatches"] for s in records),
                estimated_10epochs_hours_one_seed_warm_second_shard_prep=warm_s*5120/3600,
                estimated_10epochs_lacks="Validation, donor generation, cold storage stalls, fine-tuning and GPU throughput",
                official=val,replay_reference_updates=replay,replay_full_second_shard=resume)
    ev.write_report(learn.HERE/"pilot-results.json",result)
    print(result["total_feeds"],result["total_rows"],result["total_updates"],
          result["estimated_10epochs_hours_one_seed_warm_second_shard_prep"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",default="v9-cpu-two23")
    run(p.parse_args().name)
