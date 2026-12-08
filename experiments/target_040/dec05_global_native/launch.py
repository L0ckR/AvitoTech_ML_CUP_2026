"""Run an unmodified native trainer on one global-panel arm in its assigned GPU window."""

import argparse
import json
import shutil
import subprocess
import time

import torch

from ..dec04_native.train import main as native
from ..dec05_e125_packed.panel import json_out
from .panel import FDX, OUT


def free_mib():
    exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    return int(
        subprocess.check_output(
            [
                exe,
                "-i",
                "0",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=8,
        ).strip()
    )


def main(arm, minimum):
    name = f"exam-{arm}"
    path = FDX / name
    if (path / "source.json").is_file() and all(
        (path / f"swa-{s}.npy").is_file() for s in ("val", "test")
    ):
        return
    while (free := free_mib()) < minimum:
        print(
            "Waiting for main GPU slot:",
            free,
            "MiB free,",
            minimum,
            "required",
            flush=True,
        )
        time.sleep(45)
    total = torch.cuda.get_device_properties(0).total_memory
    budget = min(14 * 1024, free - 1024) * 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total))
    args = argparse.Namespace(
        panel="global-panel",
        arms=[name],
        bounded_features=False,
        covis=False,
        epochs=5,
        width=192,
        score_only=(path / "source.pt").is_file(),
    )
    print(
        "Native trainer",
        vars(args),
        "physical free MiB",
        free,
        "CUDA allocator cap",
        budget,
        flush=True,
    )
    start = time.monotonic()
    native(args)
    if not (path / "source.json").is_file():
        raise ValueError(f"{name} exited without its score receipt")
    json_out(
        OUT / f"{arm}-run.json",
        {
            "native": vars(args),
            "physical_free_mib": free,
            "allocator_cap": budget,
            "seconds": time.monotonic() - start,
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "record": json.loads((path / "source.json").read_bytes()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["uniform", "adapted"])
    p.add_argument("--free-mib", type=int, default=9216)
    a = p.parse_args()
    main(a.arm, a.free_mib)
