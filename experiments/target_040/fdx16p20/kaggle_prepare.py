"""Run the remaining CPU input builders after the two shared Kaggle inputs have been verified."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from kaggle.api.kaggle_api_extended import KaggleApi
from requests import RequestException

from .kaggle_continue import available_status, dataset_ready
from .configure import PROJECT, RUN, UPSTREAM
from .kaggle_inputs import write_json
from .kaggle_package import CHECKPOINT, CORPUS, TRAJECTORY, WORK, make


def checked_flat(api):
    result = api.kernels_status(TRAJECTORY)
    state = result.status.name
    if state == "COMPLETE":
        folder = WORK/"trajectory-receipt"
        token = None
        while True:
            _,token = api.kernels_output(TRAJECTORY,str(folder),file_pattern=r"(^|/)fdx-trajectory-flat\.json$",
                                         quiet=True,force=True,page_size=100,page_token=token)
            if not token:
                break
        receipt = next(folder.rglob("fdx-trajectory-flat.json"))
        expected = Path(__file__).with_name("kaggle-trajectory-flat.json")
        if json.loads(receipt.read_text())!=json.loads(expected.read_text()):
            raise ValueError("Cloud chronology or trajectory columns differ from the original flat")
        return True
    if state in ("ERROR","CANCELLED","CANCELED","FAILED"):
        raise RuntimeError(f"Flat input builder {state}: {result.failure_message}")
    return False


def dispatch(api):
    ledger = WORK/"preparation-campaign.json"
    state = json.loads(ledger.read_text()) if ledger.exists() else dict(jobs={})
    if not state.get("inputs"):
        while not checked_flat(api):
            time.sleep(75)
        while not dataset_ready(api,CORPUS,WORK/"corpus-dataset"):
            time.sleep(75)
        state["inputs"] = [TRAJECTORY,CORPUS+"/1"]
        write_json(ledger,state)
    for stage in ("content","window1","window2","window3","no_test","popularity","ranker_inputs","restore_check"):
        if stage in state["jobs"]:
            continue
        if stage=="restore_check":
            while not dataset_ready(api,CHECKPOINT,WORK/"checkpoint-dataset"):
                time.sleep(60)
        folder = make(stage)
        meta = json.loads((folder/"kernel-metadata.json").read_text())
        ref = meta["id"]
        while True:
            if available_status(api,ref) is not None:
                with TemporaryDirectory(dir=WORK) as tmp:
                    api.kernels_pull(ref,tmp,metadata=True,quiet=True)
                    remote = json.loads((Path(tmp)/"kernel-metadata.json").read_text())
                    scripts = list(Path(tmp).glob("*.py"))
                    if (not remote["is_private"] or remote["enable_gpu"] or len(scripts)!=1 or
                            scripts[0].read_text().rstrip() != (folder/"run.py").read_text().rstrip()):
                        raise ValueError(f"Different existing CPU notebook at {ref}")
                version = 1
                break
            response = api.kernels_push(str(folder),timeout=43200)
            if not response.error and response.version_number:
                version = int(response.version_number)
                break
            error = response.error or ""
            if not any(s in error.lower() for s in ("session count","at capacity","quota","concurrent")):
                raise RuntimeError(f"Kaggle rejected {ref}: {error}")
            print(f"Waiting for an available CPU slot for {ref}",flush=True)
            time.sleep(120)
        state["jobs"][stage] = dict(ref=ref,version=version)
        write_json(ledger,state)
        print(f"Dispatched {ref}/{version}",flush=True)


def collect_exploration(api):
    ref = "locker222/avito-fdx-exploration-20261122/1"
    while True:
        result = api.kernels_status(ref)
        state = result.status.name
        if state == "COMPLETE":
            break
        if state not in ("QUEUED","RUNNING"):
            raise RuntimeError(f"{ref} {state}: {result.failure_message}")
        time.sleep(60)
    folder = WORK/"exploration-result"
    token = None
    while True:
        _,token = api.kernels_output(ref,str(folder),file_pattern=r"^(train_prandom\.npz|exploration-complete\.json)$",
                                     quiet=True,force=True,page_token=token,page_size=100)
        if not token:
            break
    env = dict(os.environ,PYTHONPATH=str(UPSTREAM),AVITO_PATHS=str(RUN/"paths.toml"))
    subprocess.run([str(RUN/"locked-env/bin/python"),"-m","experiments.target_040.fdx16p20.cpu_features",
                    "exploration","--import-exploration",str(folder)],cwd=PROJECT,env=env,check=True)
    print(f"Verified and imported {ref}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-exploration",action="store_true")
    args = parser.parse_args()
    lock_name = "collect-exploration.lock" if args.collect_exploration else "preparation-campaign.lock"
    with (WORK/lock_name).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        api = KaggleApi()
        api.authenticate()
        while True:
            try:
                if args.collect_exploration:
                    collect_exploration(api)
                else:
                    dispatch(api)
                break
            except RequestException as exc:
                code = getattr(exc.response,"status_code",None)
                if code is not None and code<500 and code!=429:
                    raise
                time.sleep(60)
