"""Complete the matched two-seed adaptation checks at 384 and one full epoch."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import time

from . import folds, run
from ..weight_average import forecast


def pair(stage, split):
    with ThreadPoolExecutor(max_workers=2) as executor:
        tasks = [executor.submit(folds.command, "run", "--stage", stage, "--seed", seed,
                                 "--split", split, "--threads", 2) for seed in (42, 666)]
        for task in tasks:
            task.result()


def main():
    with (run.WORK / "stage-series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in (384, 512):
            print(f"Waiting for native endpoint forecasts at {stage}", flush=True)
            while not forecast.forecast_path("val", stage).with_suffix(".json").is_file():
                time.sleep(15)
            pair(stage, "val")
            folds.command("progress", "--stage", stage)
            result = json.loads((run.HERE / f"temporal-stage-{stage}.json").read_text())
            if result["eligible"]:
                pair(stage, "test")
                folds.command("progress", "--stage", stage, "--release")


if __name__ == "__main__":
    main()
