"""Score completed Kaggle encoders and install the six native outputs per target."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import time
import tomllib

from .configure import PROJECT, RUN, UPSTREAM
from .kaggle_inputs import write_json
from .kaggle_package import WORK, make
from .storage import digest, publish_file


def read(file):
    return json.loads(file.read_text())


def trained(model):
    ledger = WORK/("encoder-campaign.json" if model=="all_id64" else f"encoder-{model}-campaign.json")
    if not ledger.is_file():
        return None
    campaign = read(ledger)
    if not campaign["complete"]:
        return None
    runs = campaign["runs"]
    if not runs or not all(run["verified"] for run in runs):
        raise ValueError(f"Unverified training segment for {model}")
    parents = [r["ref"]+"/"+str(r["version"]) for r in runs]
    return parents[-1:] if model=="all_id64" else parents


def install(model, pinned, folder):
    output = RUN/"encoder"/model
    output.mkdir(parents=True,exist_ok=True)
    with (output/"score.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        install_locked(model,pinned,folder,output)


def install_locked(model, pinned, folder, output):
    import numpy as np
    from avito_ranker.data.flatten import read_feeds, rows_of_feeds
    from avito_ranker.features.trajectory_encoder import files, score

    parents = trained(model)
    if not parents:
        raise ValueError(f"The training ledger for {model} is incomplete")
    terminal = WORK/parents[-1].split("/")[1]/"fdx-complete.json"
    completion = read(terminal)
    record = read(folder/"fdx-encoder-scores.json")
    if (record["model"]!=model or completion["model"]!=model or
            record["step"]!=completion["step"] or completion["step"]!=completion["logical_steps"] or
            record["completion_sha256"]!=digest(terminal)):
        raise ValueError(f"Different completed encoder for {model}")
    recipe = tomllib.loads(files.recipe_file().read_text())
    plan = runpy.run_path(str(UPSTREAM/"scripts/03_train_encoder.py"))["scoring_plan"](model,recipe["scoring"])
    if set(record["targets"])!={c+"/"+t for c,t,_ in plan}:
        raise ValueError(f"Incomplete target roster for {model}")
    checks = record["native_device_check"]
    if set(checks)!=set(files.SCORE_KEYS) or any(not 0<=e<=2e-5 for e in checks.values()):
        raise ValueError(f"Native device comparison failed for {model}")
    pending, proofs = [], {}
    for content,target,chunk in plan:
        entry = record["targets"][content+"/"+target]
        split,feeds = score.target_feeds(target,recipe["scoring"]["sample_feeds"])
        table = read_feeds(split)
        offsets,sizes = (table[k].to_numpy().astype(np.int64,copy=False) for k in ("cand_off","M"))
        row_digest = hashlib.sha256()
        for pos in range(0,len(feeds),8192):
            batch = feeds[pos:pos+8192]
            rows = rows_of_feeds(offsets[batch],sizes[batch])
            row_digest.update(np.asarray(rows,dtype="<i8").tobytes())
        n = int(sizes[feeds].sum(dtype=np.int64))
        if (entry["feeds"]!=len(feeds) or entry["rows"]!=n or entry["physical_feeds"]!=chunk or
                entry["upstream_chunk"]!=chunk or entry["encoder_token_budget"]!=score.TOKEN_BUDGET or
                entry["candidate_rows_sha256"]!=row_digest.hexdigest() or
                entry["feed_indices_sha256"]!=hashlib.sha256(np.asarray(feeds,dtype="<i8").tobytes()).hexdigest() or
                set(entry["files"])!=set(files.SCORE_KEYS)):
            raise ValueError(f"Different official candidate order or scoring configuration for {model} {target}")
        for key,sha in entry["files"].items():
            src = folder/"scores"/content/target/(key+".npy")
            dest = files.score_file(content,target,model,key)
            file = dest if dest.exists() else src
            if digest(file)!=sha:
                raise ValueError(f"Unexpected score bytes at {file}")
            array = np.load(file,mmap_mode="r",allow_pickle=False)
            if array.shape!=(n,) or array.dtype!=np.float32 or any(
                    not np.isfinite(array[i:i+1_000_000]).all() for i in range(0,n,1_000_000)):
                raise ValueError(f"Invalid scores at {file}")
            del array
            if not dest.exists():
                pending.append((src,dest))
        proof = dict(**entry,completion_sha256=record["completion_sha256"])
        if "weights_sha256" in completion:
            proof["weights_sha"] = completion["weights_sha256"]
        proofs[output/f"{content}-{target}.json"] = proof
    # Validate all targets and any locally existing scores before publishing the first file.
    for src,dest in pending:
        publish_file(src,dest)
    for file,proof in proofs.items():
        write_json(file,proof)
    write_json(output/"remote-scores.json",dict(kaggle=pinned,training=parents,**record))
    print(f"Installed verified {model} predictions for {len(plan)} targets",flush=True)


def dispatch(api):
    from .kaggle_continue import push

    models = read(Path(__file__).with_name("kaggle-encoder-seeds.json"))["models"]
    ledger = WORK/"scoring-campaign.json"
    jobs = read(ledger) if ledger.is_file() else {}
    for model in models:
        if model in jobs and jobs[model].get("installed"):
            continue
        parents = trained(model)
        if not parents:
            continue
        if model not in jobs:
            folder = make("encoder_scores",parents=parents,model=model)
            ref = read(folder/"kernel-metadata.json")["id"]
            version = push(api,folder,ref)
            if version is None:
                continue
            jobs[model] = dict(ref=ref,version=version,training=parents)
            write_json(ledger,jobs)
        job = jobs[model]
        pinned = job["ref"]+"/"+str(job["version"])
        if job["training"]!=parents:
            raise ValueError(f"The training lineage changed after launching {pinned}")
        state = api.kernels_status(pinned)
        if job.get("state")!=state.status.name:
            job["state"] = state.status.name
            write_json(ledger,jobs)
            print(f"{pinned} {job['state']}",flush=True)
        if job["state"] in ("QUEUED","RUNNING"):
            continue
        if job["state"]!="COMPLETE":
            raise RuntimeError(f"{pinned} {job['state']}: {state.failure_message}")
        folder = WORK/job["ref"].split("/")[1]
        installed = RUN/"encoder"/model/"remote-scores.json"
        if installed.exists() and read(installed)["kaggle"]!=pinned:
            raise ValueError(f"Conflicting installed scoring job for {model}")
        if not installed.exists():
            token = None
            while True:
                _,token = api.kernels_output(pinned,str(folder),quiet=True,force=True,page_size=100,page_token=token,
                    file_pattern=r"^(fdx-encoder-scores\.json|scores/[^/]+/[^/]+/(fe|new|fe_noid|hmax32|hmax8|idmax32)\.npy)$")
                if not token:
                    break
        env = dict(os.environ,PYTHONPATH=str(UPSTREAM),AVITO_PATHS=str(RUN/"paths.toml"))
        subprocess.run([str(RUN/"locked-env/bin/python"),"-u","-m",__spec__.name,"--install",model,pinned,str(folder)],
                       env=env,cwd=PROJECT,check=True)
        job["installed"] = True
        write_json(ledger,jobs)
    return len(jobs)==len(models) and all(j.get("installed") for j in jobs.values())


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    from requests import RequestException

    with (WORK/"scoring-campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        api = KaggleApi()
        api.authenticate()
        print("Watching verified training receipts for the ten private encoders",flush=True)
        while True:
            try:
                if dispatch(api):
                    return
            except RequestException as exc:
                status = getattr(exc.response,"status_code",None)
                if status is not None and status<500 and status!=429:
                    raise
                print(f"Kaggle connection interrupted ({type(exc).__name__}), retrying",flush=True)
            time.sleep(60)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install",nargs=3,metavar=("MODEL","PINNED_JOB","DIRECTORY"))
    args = parser.parse_args()
    if args.install:
        name,ref,location = args.install
        install(name,ref,Path(location))
    else:
        main()
