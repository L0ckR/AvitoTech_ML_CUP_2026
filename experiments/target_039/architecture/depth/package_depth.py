"""Build a private, offline Kaggle bundle for the paired depth pilot."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXPERIMENT = "locker222/avito-039-depth-20261118"
ENTRY = """
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

code = Path("/tmp/avito-depth-code")
code.mkdir(exist_ok=True)
for name, source in sources.items():
    (code / name).write_text(source)
sidecar = base64.b64decode(sid_policy)
(code / "sid-policy.parquet").write_bytes(sidecar)
out = Path("/kaggle/working")
for name in ("depth-build.json", "depth-protocol.json", "density-fit.json"):
    (out / name).write_text(sources[name])
hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}
hashes["sid-policy.parquet"] = hashlib.sha256(sidecar).hexdigest()
(out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\\n")
os.environ.update(PYTHONPATH=str(code), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2",
                  POLARS_MAX_THREADS="2", MKL_NUM_THREADS="1")
subprocess.run([sys.executable, "-u", str(code / "kaggle_depth.py")], check=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--anchor", choices=("r02", "density"), default="r02")
    parser.add_argument("--density-version", type=int, default=2)
    parser.add_argument(
        "--fit", type=Path, default=Path("/tmp/avito-039-frozen-density")
    )
    args = parser.parse_args()
    if args.density_version < 1:
        raise ValueError("Density artifact version must be positive")
    paths = [
        ROOT / name
        for name in (
            "kaggle_neural.py",
            "neural_prepare.py",
            "neural_model.py",
            "neural_train.py",
            "neural_stream.py",
            "neural_data.py",
            "evaluate.py",
            "features.py",
            "item_priors.py",
            "experiments/neural_fulltrain_20261117/compare.py",
            "experiments/neural_hypotheses_20261117/joint_analysis.py",
            "experiments/leader_pilots_20261118/assess.py",
        )
    ]
    paths.extend(
        HERE.parent / name
        for name in (
            "assess_density.py",
            "kaggle_density.py",
            "train_density.py",
            "fit_density.py",
            "domain_overlap.py",
        )
    )
    paths.extend(
        HERE / name
        for name in (
            "assess_depth.py",
            "kaggle_depth.py",
            "train_depth.py",
            "grow_checkpoint.py",
        )
    )
    paths.extend(args.fit / name for name in ("density.txt", "density-fit.json"))
    sources = {path.name: path.read_text() for path in paths}
    sources["depth-protocol.json"] = (HERE / "protocol.json").read_text()
    if (
        json.loads(sources["density-fit.json"])["model_sha256"]
        != hashlib.sha256(sources["density.txt"].encode()).hexdigest()
    ):
        raise ValueError("Domain model hash is inconsistent")
    cached = pl.read_parquet(
        ROOT / "solution/sid-next-item-20261118/per_feed.parquet",
        columns=["feed_id", "r02", "deployment_behavioral"],
    ).sort("feed_id")
    if len(cached) != 6880 or cached["feed_id"].n_unique() != 6880:
        raise ValueError("Missing fixed SID evaluation reference")
    buffer = io.BytesIO()
    cached.write_parquet(buffer, compression="zstd")
    binary = buffer.getvalue()
    density_kernel = (
        f"locker222/avito-039-density-20261118/{args.density_version}"
        if args.anchor == "density"
        else None
    )
    build = {
        "anchor": args.anchor,
        "density_kernel": density_kernel,
        "sid_policy_sha256": hashlib.sha256(binary).hexdigest(),
    }
    sources["depth-build.json"] = json.dumps(build, indent=2) + "\n"
    for name, source in sources.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
    script = (
        "sources = "
        + repr(sources)
        + "\nsid_policy = "
        + repr(base64.b64encode(binary).decode())
        + "\n"
        + ENTRY
    )
    compile(script, "run.py", "exec")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.py").write_text(script)
    kernels = [
        "locker222/avito-full-archive-20261117/1",
        "locker222/avito-neural-full-prep-20261117/1",
        "locker222/avito-neural-full-seeds-r02-20261117/1",
    ]
    if density_kernel:
        kernels.append(density_kernel)
    metadata = {
        "id": EXPERIMENT,
        "title": "Avito 039 Depth 20261118",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": kernels,
    }
    (args.output / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "id": EXPERIMENT,
                "script_sha256": hashlib.sha256(script.encode()).hexdigest(),
                **build,
            }
        )
    )


if __name__ == "__main__":
    main()
