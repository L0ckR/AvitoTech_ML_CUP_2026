"""Continue the two owned rankers through the training horizon of their original LR schedule."""
import argparse
import fcntl
import json
import os
import select
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import continue_graph as graph, pair
from .. import evaluate as ev

PKG = __package__
FULL_EPOCHS = (2, 4, 6, 8, 10)
WORK = graph.train.WORK / "collab_input"


def check_schedule():
    order = graph.schedule()
    expected = np.arange(512)
    if len(order) != 5120 or any(not np.array_equal(np.sort(epoch), expected) for epoch in order.reshape(10, 512)):
        raise ValueError("A full epoch must visit each native source shard exactly once")
    if any(512 * epoch not in graph.CHECKPOINTS for epoch in FULL_EPOCHS):
        raise ValueError("Unavailable graph milestone")


def wait_for_first_epoch(pid):
    if pid is not None:
        fd = os.pidfd_open(pid)
        try:
            cmd = (Path("/proc") / str(pid) / "cmdline").read_bytes()
            if b"for rank_step in 80 128 256 512" not in cmd or b"collab_input" not in cmd:
                raise ValueError("The specified PID is not the first-epoch graph driver")
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            print("Waiting for the first-epoch driver", pid, flush=True)
            poll.poll()
        finally:
            os.close(fd)
    for seed in (42, 666):
        root = graph.job_for(seed)
        if not (root / "512.pt").is_file() or json.loads((root / "progress.json").read_text())["index"] < 512:
            raise RuntimeError(f"First epoch for {seed} has not completed")


def run(pid):
    check_schedule()
    with (WORK / "long-epochs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        wait_for_first_epoch(pid)
        for epoch in FULL_EPOCHS:
            stop = epoch * 512
            print("Continuing to epoch", epoch, flush=True)
            subprocess.run([sys.executable, "-u", "-m", PKG + ".continue_graph",
                            "--seeds", "42", "666", "--stop", str(stop), "--bank-mode", "mmap"], check=True)
            subprocess.run([sys.executable, "-u", "-m", PKG + ".graph_pool", "--step", str(stop),
                            "--variant", "source", "--stage", "release", "--bank-mode", "device"], check=True)
            report = pair.HERE / f"graph-pool-42-666-{stop}-source-metrics.json"
            ev.write_report(WORK / "long-epochs.json", dict(last_epoch=epoch, last_shard=stop, pool_sha=ev.sha(report)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--after-pid", type=int)
    cli.add_argument("--check-schedule", action="store_true")
    args = cli.parse_args()
    if args.check_schedule:
        check_schedule()
        print("Verified 10 full visits to each of 512 source shards for each seed")
    else:
        run(args.after_pid)
