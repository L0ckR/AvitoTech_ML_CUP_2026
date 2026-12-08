"""Build a private Kaggle script and a two-file dataset for the matched DIN pilot."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import zlib


HERE = Path(__file__).resolve().parent
DATASET = "locker222/avito-short-din-input-20261119"
KERNEL = "locker222/avito-short-din-paired-20261119"
INPUTS = ("production.npz", "randomized.npz")


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


ENTRY = '''
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zlib

working = Path("/kaggle/working")
mounts = sorted(Path("/kaggle/input").rglob("production.npz"))
if len(mounts) != 1:
    raise RuntimeError(f"Expected a single private pilot dataset, found {mounts}")
inputs = mounts[0].parent

def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1048576), b""):
            hasher.update(block)
    return hasher.hexdigest()

for name, expected in BUILD["inputs"].items():
    if digest(inputs / name) != expected:
        raise ValueError(f"Input hash differs for {name}")
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Expected a Kaggle GPU")
receipt = dict(BUILD, torch_version=torch.__version__, device=torch.cuda.get_device_name(0), outputs={})
print("Device:", receipt["device"], "Torch:", torch.__version__, flush=True)
sources = json.loads(zlib.decompress(base64.b64decode(SOURCES)))
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for name, source in sources.items():
        path = root / "experiments" / "target_039" / "short_din_pilot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    for seed in BUILD["seeds"]:
        env = {**os.environ, "PYTHONPATH": str(root), "PYTHONHASHSEED": str(seed),
               "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": "2"}
        subprocess.run(
            [sys.executable, "-m", "experiments.target_039.short_din_pilot.encoder",
             "--data", str(inputs), "--output", str(working), "--seed", str(seed)],
            check=True, cwd=root, env=env
        )
        for ext in ("json", "npz"):
            path = working / f"seed-{seed}.{ext}"
            receipt["outputs"][path.name] = digest(path)
        (working / "kaggle-receipt.json").write_text(json.dumps(receipt, indent=2))
        print("Completed seed", seed, flush=True)
'''


def stage_dataset(work):
    folder = work / "dataset"
    folder.mkdir(exist_ok=True)
    for name in INPUTS:
        src = work / "input" / name
        dst = folder / name
        if not dst.exists():
            os.link(src, dst)
        if not src.samefile(dst):
            raise ValueError(f"Staging file differs: {dst}")
    write_json(folder / "dataset-metadata.json", {
        "title": "Avito short DIN input 20261119", "id": DATASET,
        "description": "Private derived tensors for the participant's short-feed DIN experiment.",
        "licenses": [{"name": "other"}]
    })
    if {p.name for p in folder.iterdir()} != {*INPUTS, "dataset-metadata.json"}:
        raise ValueError("Unexpected files in the private dataset staging folder")


def package(work):
    files = [HERE / "encoder.py"]
    files.extend(sorted(p for p in (HERE / "vendor").rglob("*")
                        if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")))
    sources = {str(p.relative_to(HERE)): p.read_text() for p in files}
    for name, value in sources.items():
        if name.endswith(".py"):
            compile(value, name, "exec")
    payload = base64.b64encode(zlib.compress(json.dumps(sources).encode())).decode()
    build = {
        "inputs": {name: digest(work / "input" / name) for name in INPUTS},
        "sources": {str(p.relative_to(HERE)): digest(p) for p in files},
        "seeds": [42, 666], "kernel": KERNEL, "dataset": DATASET + "/1",
    }
    folder = work / "kernel"
    folder.mkdir(exist_ok=True)
    script = "SOURCES = " + repr(payload) + "\nBUILD = " + repr(build) + "\n" + ENTRY
    compile(script, "run.py", "exec")
    (folder / "run.py").write_text(script)
    write_json(folder / "kernel-metadata.json", {
        "id": KERNEL, "title": "Avito short DIN paired 20261119",
        "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": False,
        "dataset_sources": [build["dataset"]], "competition_sources": [], "kernel_sources": []
    })
    write_json(work / "build.json", {**build, "script_sha256": digest(folder / "run.py")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["stage-dataset", "package"])
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    (stage_dataset if args.step == "stage-dataset" else package)(args.work)
