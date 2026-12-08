"""Run unmodified organizer entrypoints, timing training and prediction separately."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-reference-audit")
GOLD = Path("/tmp/avito-ml-cup-2026/baseline")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["neural", "catboost"])
    p.add_argument("--compat", action="store_true")
    args = p.parse_args()
    model = args.arm
    inputs = json.loads((HERE / "inputs.json").read_text())
    script = GOLD / (model + "_baseline.py")
    assert (
        hashlib.sha256(script.read_bytes()).hexdigest()
        == inputs["files_sha256"][script.name]
    )
    required = {
        "polars": "1.14.0",
        "numpy": "1.26.4",
        "catboost": "1.2.10",
        "click": "8.1.8",
        "loguru": "0.7.3",
    }
    if model == "neural":
        required["torch"] = "2.10.0"
    versions = {k: importlib.metadata.version(k) for k in required}
    if not args.compat:
        assert versions == required, versions
    tag = model + "16" + ("-compat" if args.compat else "")
    dest = WORK / tag
    command = [sys.executable, str(script)] + (
        ["--device", "cuda"] if model == "neural" else []
    )
    stages = {
        "train": ["train", "--data", str(WORK / "data"), "--output", str(dest)],
        "predict": [
            "predict",
            "--data",
            str(WORK / "data"),
            "--model",
            str(dest / ("model.pt" if model == "neural" else "model.cbm")),
            "--output",
            str(WORK / (tag + "-validation.parquet")),
        ],
    }
    report = dict(
        versions=versions, python=sys.version.split()[0], model=model, stages={}
    )
    for name, tail in stages.items():
        t0 = time.monotonic()
        timing = WORK / (tag + "-" + name + "-time.txt")
        with (WORK / (tag + "-" + name + ".log")).open("w") as f:
            step = ["/usr/bin/time", "-f", "%e %M", "-o", str(timing), *command, *tail]
            proc = subprocess.run(step, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(
                (
                    name,
                    proc.returncode,
                    (WORK / (tag + "-" + name + ".log")).read_text()[-3000:],
                )
            )
        duration, maxrss = timing.read_text().split()
        report["stages"][name] = dict(
            seconds=float(duration),
            wall_seconds=time.monotonic() - t0,
            max_rss_kib=int(maxrss),
            args=command + tail,
        )
        (HERE / (tag + "-timing.json")).write_text(json.dumps(report, indent=2) + "\n")
        print(model, name, report["stages"][name], flush=True)
    record = json.loads((dest / "run.json").read_text())
    (HERE / (tag + "-run.json")).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
