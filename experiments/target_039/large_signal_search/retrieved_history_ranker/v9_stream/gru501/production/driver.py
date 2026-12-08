"""Run one independent GRU epoch in eight-shard turns on the shared local GPU."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-retrieved-history-ranker")
JOB = WORK / "v9-stream/gru501-cvnd"
CPU_JOB = WORK / "v9-stream/gru501-cvnd-cpu"
GPU_LOCK = WORK / "ranking-gpu.lock"
WIDTH = 8
MILESTONES = (128, 512)
YIELD_SECONDS = 8


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def report(phase, **details):
    record = dict(phase=phase, pid=os.getpid(), time=time.time(), **details)
    path = JOB / "queue-status.json"
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(path)
    print(json.dumps(record), flush=True)


def verify_cpu():
    receipt = read(HERE / "cpu.json")
    checkpoint = CPU_JOB / "cpu.pt"
    if (
        receipt["protocol_sha256"] != sha(HERE / "protocol.md")
        or receipt["replay_bitwise"] is not True
        or int(receipt["cpu_updates"]) <= 0
        or Path(receipt["checkpoint_path"]).resolve() != checkpoint.resolve()
        or receipt["checkpoint_sha256"] != sha(checkpoint)
    ):
        raise ValueError("CPU resume audit disagrees with the registered protocol or weights")
    validate_metrics(CPU_JOB, "cpu", "smoke", 218, 18461)


def validate_metrics(folder, end, mode, feeds, candidates):
    checkpoint = folder / f"{end}.pt"
    scores = folder / f"{end}-val.parquet"
    predictions = read(folder / f"{end}-val.json")
    metrics = read(folder / f"metrics-{end}.json")
    if (
        (metrics["mode"], metrics["end"], metrics["feeds"], metrics["candidates"])
        != (mode, end, feeds, candidates)
        or metrics["zero_weight_exact"] is not True
        or set(metrics["waves"]) != {"cal", "early", "late"}
        or set(metrics["standalone"]) != {"all", "cal", "early", "late"}
        or not (metrics["checkpoint_sha"] == predictions["ckpt_sha"] == sha(checkpoint))
        or not (metrics["prediction_sha"] == predictions["pred_sha"] == sha(scores))
    ):
        raise ValueError(f"Invalid fixed-roster evaluation or changed predictions for {end}")


def current():
    path = JOB / "resume.pt"
    if not path.exists():
        if (JOB / "progress.json").exists():
            raise FileNotFoundError(f"Missing optimizer state {path} despite committed progress")
        return 0, 0
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    index, step = int(state["index"]), int(state["step"])
    if not (0 < index <= MILESTONES[-1] and index % WIDTH == 0 and step > 0):
        raise ValueError(f"Invalid completed GRU shard count {index} or optimizer step {step}")
    return index, step


def execute(action, args, handles):
    subprocess.run(["bash", str(HERE / "run_local.sh"), action, *args], check=True,
                   pass_fds=tuple(handle.fileno() for handle in handles))


def gpu(action, start, end, controller):
    # Lock the same inode as retrieved_history_ranker.gpu_queue. The child inherits
    # the locked descriptor, so abrupt termination of just the driver cannot overlap jobs.
    for attempt in range(1, 3):
        report("waiting_for_gpu", action=action, index=start, target=end, attempt=attempt)
        try:
            with GPU_LOCK.open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                report("running_on_gpu", action=action, index=start, target=end, attempt=attempt)
                execute(action, ["--end", str(end), "--device", "cuda"], [controller, lease])
            return
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            report("retry_after_worker_exit", action=action, index=start, target=end)
            time.sleep(YIELD_SECONDS)


def train_until(end, controller):
    index, step = current()
    while index < end:
        stop = min(index + WIDTH, end)
        gpu("worker", index, stop, controller)
        index, new_step = current()
        if index != stop or new_step <= step:
            raise ValueError(f"Expected a completed eight-shard optimizer block ending at {stop}")
        step = new_step
        report("yielding_gpu", index=index, step=step, target=end)
        time.sleep(YIELD_SECONDS)
    if not (JOB / f"{end}.pt").is_file():
        if index != end:
            raise FileNotFoundError(f"Missing already-passed immutable checkpoint {end}.pt")
        # An interruption can commit resume.pt before the milestone copy. The
        # worker writes its derived artifacts idempotently at a completed boundary.
        gpu("worker", index, end, controller)
        if current() != (index, step) or not (JOB / f"{end}.pt").is_file():
            raise ValueError(f"Could not recover the committed milestone {end}")
        time.sleep(YIELD_SECONDS)


def forecast(end, controller):
    metrics = JOB / f"metrics-{end}.json"
    published = HERE / f"results-{end}.json"
    if not (JOB / f"{end}-val.json").is_file():
        gpu("predict", end, end, controller)
    if not metrics.is_file() or not published.is_file():
        report("evaluating_on_cpu", target=end)
        execute("evaluate", ["--job", str(JOB), "--end", str(end)], [controller])
    validate_metrics(JOB, end, "production", 14423, 1389971)
    digest = sha(metrics)
    if sha(published) != digest:
        raise ValueError(f"Published evaluation differs from the saved report for {end}")
    report("milestone_evaluated", target=end, metrics=str(metrics), metrics_sha256=digest)


def run(controller):
    try:
        verify_cpu()
        import torch

        torch.set_num_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError("Local CUDA unavailable to this launcher")
        for end in MILESTONES:
            train_until(end, controller)
            forecast(end, controller)
        index, step = current()
        report("complete", index=index, step=step, checkpoint_sha256=sha(JOB / f"{index}.pt"))
    except BaseException as error:
        report("interrupted", error=f"{type(error).__name__}: {error}")
        raise


def status():
    path = JOB / "queue-status.json"
    result = read(path) if path.exists() else {}
    lock_path = JOB / "queue.lock"
    held = False
    if lock_path.exists():
        with lock_path.open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held = True
    print(json.dumps(dict(result, controller_lock_held=held, job=str(JOB))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--launch", action="store_true")
    group.add_argument("--status", action="store_true")
    group.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.status:
        status()
        return
    if args.lock_fd is not None:
        with os.fdopen(args.lock_fd, "a") as controller:
            run(controller)
        return
    JOB.mkdir(parents=True, exist_ok=True)
    with (JOB / "queue.lock").open("a") as controller:
        try:
            fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            status()
            return
        if not args.launch:
            run(controller)
            return
        # Fail in the caller before reporting any launch if CPU artifacts are incomplete.
        verify_cpu()
        with (JOB / "driver.log").open("a") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", "-m", f"{__package__}.driver", "--lock-fd", str(controller.fileno())],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                pass_fds=(controller.fileno(),), start_new_session=True,
            )
        print(json.dumps(dict(pid=child.pid, job=str(JOB), log=str(JOB / "driver.log"))), flush=True)


if __name__ == "__main__":
    main()
