"""Release the real-input paired arm only at its verified, frozen validation weight."""
import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import pair
from .evaluate_pair import measure
from .. import evaluate as ev

RESULTS = pair.HERE / "paired-results.json"
OUTPUT = pair.HERE / "submission-covisits-ranker-paired-80.parquet"


def eligible(report):
    contrasts = ("real_vs_zero","blend_real_vs_parent","blend_real_vs_blend_zero")
    return report["shared_weight"] > 0 and all(report["waves"][w]["paired"][name]["delta"]>0
        for w in ("early","late") for name in contrasts)


def verified_decision():
    record = json.loads(RESULTS.read_text())
    ck = pair.WORK/"paired.pt"
    roster = json.loads((pair.HERE/"roster.json").read_text())
    steps = roster["source_steps"] + roster["additional_steps"]
    if (record["checkpoint_sha"] != ev.sha(ck) or record["recipe"]["source_sha"] != pair.SOURCE_SHA
            or ev.sha(pair.SOURCE) != pair.SOURCE_SHA or record["training"][-1]["steps"] != steps
            or [r["part"] for r in record["training"]] != [r["part"] for r in roster["parts"]]
            or record["training"][-1]["index"] != pair.STOP):
        raise ValueError("Final checkpoint or training trajectory differs from the validation entry")
    fresh = measure(pair.WORK/"real-val.parquet",pair.WORK/"zero-val.parquet")
    if any(record[k] != value for k,value in fresh.items()):
        raise ValueError("Frozen paired validation result or its prediction hashes changed")
    if eligible(fresh) != fresh["passes_predeclared_checks"]:
        raise ValueError("Release and evaluation criteria disagree")
    return record


def main(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    with (pair.WORK/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record = verified_decision()
        if not eligible(record):
            print("No release: frozen paired validation gate did not pass.",flush=True)
            return
        if args.check_only:
            print("Eligible",record["shared_weight"],record["checkpoint_sha"],flush=True)
            return
        if args.cuda_memory_gib is not None:
            if args.device!="cuda" or args.cuda_memory_gib<=0:
                raise ValueError("A positive allocator cap requires CUDA")
            total=torch.cuda.get_device_properties(args.device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.,args.cuda_memory_gib*2**30/total))
        args.microbatch = record["recipe"]["microbatch"]
        recipe, models, opts = pair.initial(args.device)
        records = pair.restore(pair.WORK/"paired.pt", recipe, models, opts)
        if recipe != record["recipe"] or records != record["training"]:
            raise ValueError("Restored checkpoint differs from validation metadata")
        with TemporaryDirectory(dir=pair.WORK) as temp:
            path = Path(temp)
            pair.forecast({"real":models["real"]},args,split="test",output=path)
            release = ev.build_test(path/"real-test.parquet",OUTPUT,record["shared_weight"])
        release.update(checkpoint_sha256=record["checkpoint_sha"], parent_sha256=record["parent_sha"],
                       val_prediction_sha256=record["predictions"], val_data_sha256=record["data_sha"],
                       validation_report_sha256=ev.sha(RESULTS), frozen_weight=record["shared_weight"])
        ev.write_report(pair.HERE/"submission.json",release)
        print(json.dumps(release,indent=2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    cli.add_argument("--bank-mode",choices=("mmap","device"),default="mmap")
    cli.add_argument("--cuda-memory-gib",type=float)
    cli.add_argument("--check-only",action="store_true")
    main(cli.parse_args())
