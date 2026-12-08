"""Build an offline private Kaggle trial from the verified width run."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.production_coverage.package_full import digest, mount_record

BASE = Path("/tmp/avito-width-paired-kaggle-039-v1")
RUN = Path("/tmp/avito-width-paired-v1")
BASE_SHA = "83c5f1d1e2cf3c775fd9ed9ed7dbe9d82bb5c09fbf478769ca69083bfd440d19"
KERNEL = "locker222/avito-039-wide-rates-20261119"
MOVE = "experiments.target_039.wide_ranker.rate_trial.train"
ENTRY = """
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def launch():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--working", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    mounted = {}
    for key, record in build["mounts"].items():
        owner, name, _ = build["kernel_inputs"][record["kernel"]].split("/")
        places = (args.inputs / "notebooks" / owner / name, args.inputs / name)
        paths = {p for p in (place / record["file"] for place in places) if p.is_file()}
        if len(paths) != 1:
            raise FileNotFoundError(f"Expected one pinned input for {key}")
        path = paths.pop()
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Mounted input differs from the verified file: {key}")
        mounted[key] = path
    args.working.mkdir(parents=True, exist_ok=True)
    (args.working / "rate-build.json").write_text(json.dumps(build, indent=2) + "\\n")
    print(json.dumps({"verified_inputs": len(mounted)}), flush=True)
    if args.audit_only:
        return
    with TemporaryDirectory(prefix="avito-rate-code-") as folder:
        code = Path(folder)
        for key, source in sources.items():
            if hashlib.sha256(source.encode()).hexdigest() != build["sources_sha256"][key]:
                raise ValueError(f"Bundle contains the wrong source {key}")
            target = code / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source)
        opts = dict(os.environ, PYTHONPATH=str(code), OPENBLAS_NUM_THREADS="2",
                    OMP_NUM_THREADS="2", POLARS_MAX_THREADS="3", MKL_NUM_THREADS="1")
        subprocess.run([
            sys.executable, "-u", "-m", build["module"],
            "--prepared", str(mounted["preparation"].parent),
            "--r02", str(mounted["ensemble"].parent), "--sid", str(mounted["sid"]),
            "--width", str(mounted["width_execution"].parent), "--output", str(args.working.resolve()),
        ], cwd=code, env=opts, check=True)

if __name__ == "__main__":
    launch()
"""


def package(output, base, run):
    path = base / "run.py"
    if digest(path) != BASE_SHA:
        raise ValueError("Expected the submitted width-pilot package")
    contents = ast.parse(path.read_text()).body
    sources, original = (ast.literal_eval(assignment.value) for assignment in contents[:2])
    receipt = json.loads((HERE.parent / "execution.json").read_text())
    if (
        receipt["state"] != "completed_and_independently_replayed"
        or receipt["script_sha256"] != BASE_SHA
        or digest(run / "width-execution.json") != receipt["remote_file_sha256"]["width-execution.json"]
    ):
        raise ValueError("Expected the audited production weights and original R execution")
    previous = json.loads((run / "width-execution.json").read_text())
    if previous["state"] != "completed" or previous["widths"]["wide"] != 256:
        raise ValueError("The source trial has no completed wider production checkpoints")
    keys = ("preparation", "prior_map", "default_prior", "ensemble", "sid")
    mounts = {key: original["mounts"][key] for key in keys}
    mounts["width_execution"] = mount_record("width", "width-execution.json", run / "width-execution.json")
    protocol = json.loads((HERE / "protocol.json").read_text())
    for seed in protocol["seeds"]:
        relative = f"seed-{seed}/wide/model-P.pt"
        record = mount_record("width", relative, run / relative)
        if record["sha256"] != previous["seeds"][str(seed)]["files"]["wide/model-P.pt"]:
            raise ValueError("Downloaded wide checkpoint differs from its seed receipt")
        mounts[f"wide_P_{seed}"] = record
    kernel_inputs = {kind: original["kernel_inputs"][kind] for kind in ("prepared", "r02", "sid")}
    kernel_inputs["width"] = f'{receipt["kernel"]}/{receipt["version"]}'
    for path in (
        ROOT / "experiments/target_039/production_coverage/full_run.py",
        HERE / "train.py", HERE / "protocol.json",
    ):
        sources[str(path.relative_to(ROOT))] = path.read_text()
    for key, data in sources.items():
        if key.endswith(".py"):
            compile(data, key, "exec")
    build = {
        "module": MOVE, "kernel_inputs": kernel_inputs, "mounts": mounts,
        "protocol": protocol, "source_width_script_sha256": BASE_SHA,
        "sources_sha256": {key: hashlib.sha256(data.encode()).hexdigest() for key, data in sources.items()},
    }
    script = f"sources = {sources!r}\nbuild = {build!r}\n" + ENTRY
    compile(script, "run.py", "exec")
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.py").write_text(script)
    metadata = json.loads((base / "kernel-metadata.json").read_text())
    if not metadata["is_private"] or metadata["enable_internet"] or not metadata["enable_gpu"]:
        raise ValueError("Expected the offline private GPU configuration")
    metadata.update(id=KERNEL, title="Avito 039 Wide Rates 20261119", kernel_sources=list(kernel_inputs.values()))
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"kernel": KERNEL, "sha256": digest(output / "run.py"), "pinned_mounts": len(mounts)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--base", type=Path, default=BASE)
    cli.add_argument("--width", type=Path, default=RUN)
    args = cli.parse_args()
    print(json.dumps(package(args.output, args.base, args.width)))
