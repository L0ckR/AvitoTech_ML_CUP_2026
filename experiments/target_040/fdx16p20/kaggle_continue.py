"""Launch and continue private Kaggle encoder sessions while slots and verified inputs become available."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tomllib

from requests import HTTPError, RequestException
from kaggle.api.kaggle_api_extended import ApiGetDatasetRequest, KaggleApi

from .configure import RUN
from .kaggle_inputs import write_json
from .kaggle_package import CHECKPOINT, CORPUS, OWNER, SEEDS, WORK, cold_parts, make
from .storage import digest


def dataset_ready(api, ref, folder):
    try:
        request = ApiGetDatasetRequest()
        request.owner_slug,request.dataset_slug = ref.split("/")
        with api.build_kaggle_client() as client:
            dataset = client.datasets.dataset_api_client.get_dataset(request)
    except HTTPError as exc:
        if exc.response is not None and exc.response.status_code in (403,404):
            return False
        raise
    if dataset.ref!=ref or not dataset.is_private:
        raise ValueError(f"Expected the owned private input {ref}")
    if (dataset.current_version_number or 0)<1:
        return False
    listing, token = {}, None
    while True:
        try:
            result = api.dataset_list_files(ref+"/1", page_token=token, page_size=200)
        except HTTPError as exc:
            if exc.response is not None and exc.response.status_code in (403,404):
                return False
            raise
        listing.update((f.name, f.total_bytes) for f in result.files or [])
        token = result.next_page_token
        if not token:
            break
    expected = {f.name:f.stat().st_size for f in folder.iterdir() if f.name!="dataset-metadata.json"}
    if expected != listing:
        if str(api.dataset_status(ref)).lower() != "ready":
            return False
        raise ValueError(f"Kaggle file set or sizes differ for {ref}/1")
    print(f"Verified private {ref}/1 with {len(listing)} files and {sum(listing.values()):,} bytes", flush=True)
    return True


def available_status(api, ref):
    try:
        return api.kernels_status(ref)
    except HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return None
        raise
    except ValueError as exc:
        # Kaggle also returns 403 for a nonexistent private slug. Check our own listing.
        cause = exc.__cause__ or exc.__context__
        response = getattr(cause,"response",None)
        if response is not None and response.status_code == 403:
            owned = api.kernels_list(mine=True,search=ref.split("/")[1],page_size=100) or []
            if not any(item.ref==ref for item in owned):
                return None
        raise


def push(api, folder, ref, *, gpu=True):
    # Recover a job accepted immediately before a local process interruption.
    existing = available_status(api, ref)
    if existing is not None:
        with TemporaryDirectory(dir=WORK) as temp:
            api.kernels_pull(ref, temp, metadata=True, quiet=True)
            meta = json.loads((Path(temp)/"kernel-metadata.json").read_text())
            files = list(Path(temp).glob("*.py"))
            if (not meta["is_private"] or bool(meta["enable_gpu"])!=gpu or meta["enable_internet"] or len(files)!=1
                    or files[0].read_text().rstrip() != (folder/"run.py").read_text().rstrip()):
                raise ValueError(f"Existing {ref} has different code or settings")
        # New segment slugs are issued once. Any subsequent repair records its own returned version.
        return 1
    accelerator = {"acc":"NvidiaTeslaT4"} if gpu else {}
    result = api.kernels_push(str(folder), timeout=43200, **accelerator)
    error = result.error or ""
    if any(word in error.lower() for word in ("session count", "quota", "at capacity", "too many concurrent")):
        return None
    if error or not result.version_number:
        raise RuntimeError(f"Kaggle rejected {ref}: {error}")
    return int(result.version_number)


def follow(api, ref, folder):
    log = folder/"kaggle.log"
    cli = Path(sys.executable).with_name("kaggle")
    with log.open("a") as stdout:
        reader = None
        try:
            last = None
            while True:
                try:
                    result = api.kernels_status(ref)
                except RequestException:
                    time.sleep(30)
                    continue
                state = result.status.name.upper()
                if state != last:
                    print(f"{ref} {state}", flush=True)
                    last = state
                if state == "COMPLETE":
                    break
                if state in ("ERROR","CANCELLED","CANCELACKNOWLEDGED","TIMEDOUT","FAILED"):
                    raise RuntimeError(f"{ref} {state}: {result.failure_message}")
                if state == "RUNNING" and (reader is None or reader.poll() is not None):
                    reader = subprocess.Popen([str(cli),"kernels","logs","--follow",ref],stdout=stdout,stderr=stdout)
                time.sleep(45)
        finally:
            if reader is not None and reader.poll() is None:
                reader.terminate()
                reader.wait(timeout=15)
    token = None
    while True:
        _, token = api.kernels_output(ref, str(folder), file_pattern=r"(^|/)(fdx-[\w-]+|current)\.json$",
                                      force=True,quiet=True,page_token=token,page_size=100)
        if not token:
            break


def import_final(api, ref, folder, receipt):
    opts = tomllib.loads((RUN/"paths.toml").read_text())
    dest = Path(opts["encoder"]["checkpoints"]["all_id64"])
    if dest.exists():
        if digest(dest) != receipt["weights_sha256"]:
            raise ValueError("A different local encoder already occupies the destination")
    else:
        with TemporaryDirectory(dir=dest.parent) as stage:
            token = None
            while True:
                _, token = api.kernels_output(ref,stage,file_pattern=r"^ckpt_v3\.pt$",force=True,quiet=True,
                                              page_token=token,page_size=100)
                if not token:
                    break
            staged = Path(stage)/"ckpt_v3.pt"
            if digest(staged)!=receipt["weights_sha256"]:
                raise ValueError("Downloaded final weights differ from the saved Kaggle model")
            staged.rename(dest)
    local = RUN/"encoder/all_id64/complete.json"
    local.parent.mkdir(parents=True,exist_ok=True)
    write_json(local,dict(**receipt,weights_sha=receipt["weights_sha256"],kaggle=ref))


def collect_seeds(api):
    expected = json.loads(Path(__file__).with_name("kaggle-encoder-schedules.json").read_text())
    primary = json.loads(Path(__file__).with_name("kaggle-initial-id64.json").read_text())
    while True:
        status = api.kernels_status(SEEDS)
        if status.status.name == "COMPLETE":
            break
        if status.status.name not in ("RUNNING","QUEUED"):
            raise RuntimeError(f"{SEEDS} {status.status.name}: {status.failure_message}")
        time.sleep(60)
    final = WORK/"verified-preparation/encoder_specs/fdx-encoder-seeds.json"
    final.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=final.parent) as t:
        api.kernels_output(SEEDS,t,file_pattern=r"^fdx-encoder-seeds\.json$",force=True,quiet=True,page_size=100)
        staged = Path(t)/final.name
        result = json.loads(staged.read_text())
        if result["seed"] != primary["seed"] or set(result["models"]) != {
                f"{c}_{v}" for c in expected for v in ("id64","id128_bias")}:
            raise ValueError("Incomplete encoder seed roster on Kaggle")
        for corpus,schedule in expected.items():
            for variant,width in (("id64",64),("id128_bias",128)):
                model = result["models"][f"{corpus}_{variant}"]
                arrays = model["sparse"]
                columns = {"id_emb.weight":width,**({"id_bias.weight":1} if width==128 else {})}
                if (any(model[k]!=v for k,v in schedule.items()) or set(arrays)!=set(columns) or
                        any(arrays[k]["shape"]!=[schedule["id_rows"],n] or len(arrays[k]["sha256"])!=64
                            for k,n in columns.items())):
                    raise ValueError(f"Wrong initialization or schedule for {corpus}_{variant}")
        if result["models"]["all_id64"]["sparse"]["id_emb.weight"]["sha256"] != primary["sha256"]:
            raise ValueError("Unexpected initialization of the previously migrated encoder")
        if final.exists() and final.read_bytes()!=staged.read_bytes():
            raise ValueError("The pinned Kaggle seed reference changed")
        staged.replace(final)
    print(f"Verified ten Kaggle seed tables and native schedules from {SEEDS}",flush=True)
    return result


def campaign(api, model="all_id64", seeds=None):
    cold = model != "all_id64"
    if cold:
        corpus, _ = cold_parts(model)
        spec = seeds["models"][model]
        target = spec["logical_steps"]
    else:
        inputs = {CHECKPOINT:WORK/"checkpoint-dataset", CORPUS:WORK/"corpus-dataset"}
        while inputs:
            for ref, folder in list(inputs.items()):
                if dataset_ready(api,ref,folder):
                    del inputs[ref]
            if inputs:
                time.sleep(60)
        target = 7866
    ledger = WORK/(f"encoder-{model}-campaign.json" if cold else "encoder-campaign.json")
    record = json.loads(ledger.read_text()) if ledger.exists() else dict(runs=[], complete=False)
    if record["complete"]:
        return
    parent_step = 0 if cold else 1255
    parent_sha = None if cold else digest(WORK/"checkpoint-dataset/current.json")
    parents = []
    for segment in range(1,target-parent_step+1):
        slug = f"avito-fdx-{model.replace('_','-')}-s{segment:03d}-20261122"
        folder,ref = WORK/slug,f"{OWNER}/{slug}"
        if len(record["runs"]) < segment:
            built = make("cold_encoder" if cold else "encoder",segment,parents,model=model)
            if built != folder or json.loads((folder/"kernel-metadata.json").read_text())["id"] != ref:
                raise ValueError("Unexpected encoder job name")
            print(f"Requesting a Kaggle GPU for {ref}",flush=True)
            version = push(api,folder,ref)
            while version is None:
                print(f"Waiting for Kaggle GPU capacity for segment {segment}",flush=True)
                time.sleep(180)
                version = push(api,folder,ref)
            record["runs"].append(dict(ref=ref,version=version))
            write_json(ledger,record)
        run = record["runs"][segment-1]
        if run["ref"] != ref:
            raise ValueError("Encoder campaign contains an unrelated job")
        pinned = ref+"/"+str(run["version"])
        if not run.get("verified"):
            follow(api,pinned,folder)
        complete = folder/"fdx-complete.json"
        if complete.exists() and not cold:
            receipt = json.loads(complete.read_text())
            if receipt["step"]!=target or receipt["logical_steps"]!=target or receipt["restored_step"]!=parent_step:
                raise ValueError("Unexpected final optimizer step")
            import_final(api,pinned,folder,receipt)
            record.update(complete=True,weights_sha256=receipt["weights_sha256"])
            run.update(verified=True,step=receipt["step"])
            write_json(ledger,record)
            print(f"Imported full all_id64 encoder at step {receipt['step']}",flush=True)
            return
        delta_dir = folder/"optimizer-delta"
        delta = json.loads((delta_dir/"fdx-delta.json").read_text())
        if cold and segment == 1:
            seed_path = folder/"fdx-seed.json"
            anchor = json.loads(seed_path.read_text())
            if (anchor["step"]!=0 or anchor["logical_steps"]!=target or anchor["seed"]!=seeds["seed"] or
                    anchor["identity"]["model"]!=model or anchor["sparse"]!=spec["sparse"]):
                raise ValueError(f"Wrong root of the trained encoder at {pinned}")
            parent_sha = digest(seed_path)
            record["base_sha256"] = parent_sha
        if (delta["parent_step"]!=parent_step or delta["parent_sha256"]!=parent_sha or delta["step"]<=parent_step
                or delta["step"]>target or delta["segment"]!=segment or
                (cold and delta["base_sha256"]!=record["base_sha256"]) or
                digest(delta_dir/"current.json")!=delta["pointer_sha256"]):
            raise ValueError(f"Broken optimizer lineage at {pinned}")
        previous_step = parent_step
        parent_step, parent_sha = delta["step"], delta["pointer_sha256"]
        parents.append(pinned)
        run.update(verified=True,step=parent_step,pointer_sha256=parent_sha)
        if cold and parent_step == target:
            receipt = json.loads(complete.read_text())
            if (receipt["model"]!=model or receipt["logical_steps"]!=target or receipt["step"]!=target or
                    receipt["restored_step"]!=previous_step or receipt["format"]!="seed+optimizer-deltas" or
                    receipt["pointer_sha256"]!=parent_sha or receipt["base_sha256"]!=record["base_sha256"]):
                raise ValueError(f"Unexpected terminal model receipt at {pinned}")
            dest = RUN/"encoder"/model/"remote-complete.json"
            dest.parent.mkdir(parents=True,exist_ok=True)
            write_json(dest,dict(**receipt,segments=parents,seeds=SEEDS))
            record.update(complete=True,step=target)
        write_json(ledger,record)
        if record["complete"]:
            print(f"Verified full {model} encoder at step {target}, stored on Kaggle",flush=True)
            return
    raise ValueError("The encoder failed to finish within its published number of updates")


def cold_campaign(api,model,seeds,*,skip_busy=False):
    with (WORK/("encoder-"+model+".lock")).open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | (fcntl.LOCK_NB if skip_busy else 0))
        except BlockingIOError:
            return False
        campaign(api,model,seeds)
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cold-series",action="store_true")
    group.add_argument("--model",help="Follow an independently issued seed-start encoder")
    args = parser.parse_args()
    if args.model:
        cold_parts(args.model)
    controller = ("encoder-cold-series" if args.cold_series else
                  "encoder-controller-"+args.model if args.model else "encoder-campaign")
    with (WORK/(controller+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        api = KaggleApi()
        api.authenticate()
        while True:
            try:
                if args.cold_series:
                    seeds = collect_seeds(api)
                    order = ["no_test_id64","all_id128_bias","no_test_id128_bias"]
                    order.extend(f"window{i}_{v}" for i in (1,2,3) for v in ("id64","id128_bias"))
                    pending = [model for model in order if not cold_campaign(api,model,seeds,skip_busy=True)]
                    for model in pending:
                        cold_campaign(api,model,seeds)
                elif args.model:
                    cold_campaign(api,args.model,collect_seeds(api))
                else:
                    campaign(api)
                break
            except RequestException as exc:
                status = getattr(exc.response,"status_code",None)
                if status is not None and status < 500 and status != 429:
                    raise
                print(f"Kaggle connection interrupted ({type(exc).__name__}, status={status}), retrying", flush=True)
                time.sleep(60)
