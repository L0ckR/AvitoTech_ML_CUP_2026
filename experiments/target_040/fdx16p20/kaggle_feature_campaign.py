"""Dispatch native feature conversion as soon as each target has verified terminal scores."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

from .configure import PROJECT, RUN, UPSTREAM
from .kaggle_encoder_features import TARGETS, WINDOWS, source_plan
from .kaggle_inputs import write_json
from .kaggle_package import WORK, make
from .storage import digest, publish_file


def read(file):
    return json.loads(file.read_text())


def pinned(job):
    return job["ref"]+"/"+str(job["version"])


def dependencies(target, scores, jobs):
    parents = jobs if target=="train" else scores
    expected = source_plan(target)
    if not all(parents.get(name,{}).get("verified" if target=="train" else "installed") for name in expected):
        return None
    return [pinned(parents[name]) for name in expected]


def layout_file():
    return WORK/"verified-preparation/encoder_layout/encoder-layout/fdx-encoder-layout.json"


def verify_lineage(target, record, expected):
    layout = read(layout_file())
    roster = layout["splits"]["train"] if target=="train" else layout["targets"][target]
    if (record["target"] != target or record["rows"] != roster["rows"]
            or record["layout_sha256"] != digest(layout_file()) or set(record["parents"]) != set(source_plan(target))):
        raise ValueError(f"Different source layout or size for {target}")
    for model,ref in zip(source_plan(target),expected,strict=True):
        local = WORK/ref.split("/")[1]
        src = local/"encoder-features"/("fdx-features-"+model+".json") if target=="train" else local/"fdx-encoder-scores.json"
        proof = record["parents"][model]
        if proof["kaggle"] != ref or proof["sha256"] != digest(src):
            raise ValueError(f"Different parent for {target}/{model}")
        if target!="train":
            terminal = read(RUN/"encoder"/model/"remote-scores.json")
            if terminal["kaggle"] != ref or any(terminal[k]!=proof[k] for k in ("step","completion_sha256")):
                raise ValueError(f"Different trained encoder for {target}/{model}")


def install(target,ref,folder):
    import numpy as np
    from avito_ranker.features.names import ENCODER_INPUTS
    from avito_ranker.paths import path
    from .kaggle_encoder_features import output_names

    record = read(folder/("fdx-features-"+target+".json"))
    jobs = read(WORK/"feature-campaign.json")
    if pinned(jobs[target])!=ref:
        raise ValueError("Different launched feature job")
    verify_lineage(target,record,jobs[target]["parents"])
    if set(record["files"])!=set(output_names(target)):
        raise ValueError(f"Incorrect output roster for {target}")
    if target in WINDOWS:
        return  # The train join consumes the three compact blocks directly on Kaggle.
    cache = path("data.feature_cache")/target
    cache.mkdir(parents=True,exist_ok=True)
    coverage = np.load(layout_file().parent/(target+"-presence.npy"),mmap_mode="r")
    rows = record["rows"]
    optional = {"pre_hmax32_c","pre_hmax8_c","pre_idmax32"}
    pending = []
    for key,sha in record["files"].items():
        dest = cache/(key+".npy")
        source = dest if dest.exists() else folder/(key+".npy")
        if digest(source)!=sha:
            raise ValueError(f"Different official feature {target}/{key}")
        array = np.load(source,mmap_mode="r",allow_pickle=False)
        if array.shape!=(rows,) or array.dtype!=np.float32:
            raise ValueError(f"Invalid dimensions for {target}/{key}")
        for i in range(0,rows,1_000_000):
            stop = min(rows,i+1_000_000)
            values = array[i:stop]
            if np.isinf(values).any():
                raise ValueError(f"Infinite {target}/{key} value")
            if key in ENCODER_INPUTS:
                bits = np.unpackbits(coverage[i//8:(stop+7)//8],bitorder="little")[:stop-i]
                if not np.array_equal(np.isfinite(values),bits):
                    raise ValueError(f"Incorrect temporal coverage for {target}/{key}")
            elif key not in optional and np.isnan(values).any():
                raise ValueError(f"Unexpected missing fine-tune input in {target}/{key}")
        if source!=dest:
            pending.append((source,dest))
    for source,dest in pending:
        publish_file(source,dest)
    write_json(RUN/"cpu"/("kaggle-encoder-features-"+target+".json"),dict(kaggle=ref,**record))
    print(f"Installed {len(record['files'])} native {target} inputs",flush=True)


def dispatch(api):
    from .kaggle_continue import push
    score_file = WORK/"scoring-campaign.json"
    scores = read(score_file) if score_file.exists() else {}
    ledger = WORK/"feature-campaign.json"
    jobs = read(ledger) if ledger.exists() else {}
    if not ledger.exists():
        write_json(ledger,jobs)
    for target in TARGETS:
        if jobs.get(target,{}).get("verified"):
            continue
        parents = dependencies(target,scores,jobs)
        if parents is None:
            continue
        if target not in jobs:
            folder = make("encoder_features",parents=parents,target=target)
            ref = read(folder/"kernel-metadata.json")["id"]
            version = push(api,folder,ref,gpu=False)
            if version is None:
                continue
            jobs[target] = dict(ref=ref,version=version,parents=parents)
            write_json(ledger,jobs)
        job = jobs[target]
        if job["parents"]!=parents:
            raise ValueError(f"Changed parents for {target}")
        ref = pinned(job)
        status = api.kernels_status(ref)
        if job.get("state")!=status.status.name:
            job["state"] = status.status.name
            write_json(ledger,jobs)
            print(ref,job["state"],flush=True)
        if job["state"] in ("QUEUED","RUNNING"):
            continue
        if job["state"]!="COMPLETE":
            raise RuntimeError(f"{ref} {job['state']}: {status.failure_message}")
        root = WORK/job["ref"].split("/")[1]
        file = "encoder-features/fdx-features-"+target+".json"
        token = None
        pattern = "^"+re.escape(file)+"$" if target in WINDOWS else r"^encoder-features/(fdx-features-\w+\.json|\w+\.npy)$"
        while True:
            _,token = api.kernels_output(ref,str(root),file_pattern=pattern,quiet=True,force=True,page_size=100,page_token=token)
            if not token:
                break
        env = dict(os.environ,PYTHONPATH=str(UPSTREAM),AVITO_PATHS=str(RUN/"paths.toml"))
        subprocess.run([str(RUN/"locked-env/bin/python"),"-u","-m",__spec__.name,"--install",target,ref,str(root/"encoder-features")],
                       cwd=PROJECT,env=env,check=True)
        job["verified"] = True
        write_json(ledger,jobs)
    return all(jobs.get(t,{}).get("verified") for t in TARGETS)


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    from requests import RequestException
    with (WORK/"feature-campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        api = KaggleApi()
        api.authenticate()
        print("Waiting for terminal scores to build native train, validation and test features",flush=True)
        while True:
            try:
                if dispatch(api):
                    return
            except RequestException as exc:
                status = getattr(exc.response,"status_code",None)
                if status is not None and status<500 and status!=429:
                    raise
                print(f"Retrying Kaggle after {type(exc).__name__}",flush=True)
            time.sleep(60)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install",nargs=3,metavar=("TARGET","PINNED_JOB","DIRECTORY"))
    args = parser.parse_args()
    if args.install:
        target,ref,folder = args.install
        install(target,ref,Path(folder))
    else:
        main()
