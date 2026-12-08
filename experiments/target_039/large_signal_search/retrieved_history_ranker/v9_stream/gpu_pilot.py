"""Continue the owned v9 ranker between graph jobs on the single local GPU."""
import argparse
import json
import subprocess
import time

from . import learn
from .. import evaluate as ev
from ..gpu_queue import lease
from ..collab_input import graph_pool


def run(after):
    horizons = {256: (16,), 512: (128, 512)}
    pooled = graph_pool.WORK / f"graph-pool-42-666-{after}-source.lock"
    deadline = time.monotonic() + 6 * 3600
    print("Waiting for graph pool", after, flush=True)
    while not pooled.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Graph {after} evaluation has not started")
        time.sleep(1)
    with lease("cuda"):
        if not (graph_pool.pair.HERE / f"candidate-{after}.json").is_file():
            raise ValueError(f"The graph {after} driver did not finish its verification")
        name = "v9-adam23-gpu"
        # Both CLIs use the pinned Numba/PyTorch stack and the exact same physical
        # batch cap. The ten-epoch LR schedule is retained for future continuation.
        entry = ["bash", str(learn.HERE / "run_local.sh")]
        args = ["--name", name, "--device", "cuda", "--threads", "2",
                "--micro-feeds", "128", "--micro-slots", "14000", "--cuda-memory-gib", "10"]
        job = learn.ROOT / name
        if after == 512:
            pilot = json.loads((learn.HERE / "gpu-16.json").read_text())
            if pilot["weights_sha"] != ev.sha(job/"16.pt") or not (job/"resume.pt").is_file():
                raise ValueError("The independently trained pilot weights are missing")
        for stop in horizons[after]:
            card = learn.HERE / f"gpu-{stop}.json"
            if card.is_file() and json.loads(card.read_text())["weights_sha"] == ev.sha(job/f"{stop}.pt"):
                continue
            started = time.monotonic()
            subprocess.run([*entry, "learn", *args, "--seed","23","--epochs","10","--stop",str(stop)], check=True)
            trained = time.monotonic()
            subprocess.run([*entry, "predict", *args, "--at",str(stop),"--split","val","--compare"], check=True)
            metrics = json.loads((job / f"{stop}-comparison.json").read_text())
            ev.write_report(card, dict(training_wall_seconds=trained-started, validation_wall_seconds=time.monotonic()-trained,
                            metrics=metrics, training_receipt_sha=ev.sha(job/"progress.json"), weights_sha=ev.sha(job/f"{stop}.pt")))
            print("v9 GPU", stop, {w:v["native_v9"] for w,v in metrics["waves"].items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--after-graph",type=int,choices=(256,512),default=256)
    run(cli.parse_args().after_graph)
