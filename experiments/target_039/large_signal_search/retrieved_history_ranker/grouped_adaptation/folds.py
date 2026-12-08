"""Build the author-style user-grouped OOF benchmark and its eligible local test file."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import subprocess
import time

from . import run
from .. import evaluate as ev


def command(module, *args):
    subprocess.run(["bash", str(run.HERE/"run_local.sh"), module, *map(str, args)], check=True)


def verify_or_run(fold, seed, which):
    directory = run.WORK/f"fold{fold}"
    path = directory / f"{seed}-{which}.parquet"
    receipt = path.with_suffix(".json")
    if path.exists() and receipt.exists():
        note = json.loads(receipt.read_text())
        if (note["sha"] == ev.sha(path) and note["weights_sha"] == ev.sha(directory/f"adapted-{seed}.pt")
                and note.get("prediction_inputs_sha") == ev.sha(run.HERE/f"inputs-{which}.json")
                and note["fold"] == fold and note["seed"] == seed):
            return
    command("run", "--seed", seed, "--fold", fold, "--split", which)


def member(seed, which):
    for fold in range(5):
        verify_or_run(fold, seed, which)


def pair(which):
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(member, seed, which) for seed in (42, 666)]
        for future in futures:
            future.result()


def main():
    with (run.WORK/"oof-series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not json.loads((run.HERE/"temporal.json").read_text())["eligible"]:
            raise ValueError("Full-network adaptation did not transfer in both chronological windows")
        print("Waiting for the two test forecasts of the chronological run", flush=True)
        while not all((run.WORK/"temporal"/f"{s}-test.json").exists() for s in (42,666)):
            time.sleep(5)
        pair("val")
        command("evaluate", "--mode", "oof")
        if json.loads((run.HERE/"oof.json").read_text())["eligible"]:
            pair("test")
            command("evaluate", "--mode", "oof", "--release")


if __name__ == "__main__":
    main()
