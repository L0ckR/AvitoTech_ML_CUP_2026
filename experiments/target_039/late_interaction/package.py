"""Build the private late-interaction Kaggle experiment without launching it."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPERIMENT = "locker222/avito-039-late-interaction-20261118"
ENTRY = """
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

code = Path("/tmp/avito-interaction-code")
code.mkdir(exist_ok=True)
for name, source in sources.items():
    (code / name).write_text(source)
sidecar = base64.b64decode(sid_policy)
(code / "sid-policy.parquet").write_bytes(sidecar)
out = Path("/kaggle/working")
for name in ("build.json", "protocol.json"):
    (out / name).write_text(sources[name])
hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}
hashes["sid-policy.parquet"] = hashlib.sha256(sidecar).hexdigest()
(out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\\n")
os.environ.update(PYTHONPATH=str(code), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2",
                  POLARS_MAX_THREADS="2", MKL_NUM_THREADS="1")
subprocess.run([sys.executable, "-u", str(code / "kaggle_interaction.py")], check=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = [
        ROOT / name for name in (
            "kaggle_neural.py", "neural_prepare.py", "neural_model.py", "neural_train.py",
            "neural_stream.py", "neural_data.py", "evaluate.py", "features.py", "item_priors.py",
            "experiments/neural_fulltrain_20261117/compare.py",
            "experiments/neural_hypotheses_20261117/joint_analysis.py",
            "experiments/target_039/architecture/train_density.py",
            "experiments/target_039/joint_training/train_joint.py",
        )
    ]
    paths.extend(HERE / name for name in (
        "assess_interaction.py", "kaggle_interaction.py", "model.py", "objective.py",
        "train_interaction.py", "protocol.json",
    ))
    sources = {path.name: path.read_text() for path in paths}
    prior = ROOT / "experiments/leader_pilots_20261118"
    sources["leader_stage.py"] = (prior / "kaggle_job.py").read_text()
    sources["pilot_assess.py"] = (prior / "assess.py").read_text()
    sid = ROOT / "solution/sid-next-item-20261118"
    cache = pl.read_parquet(
        sid / "per_feed.parquet", columns=["feed_id", "r02", "deployment_behavioral"],
    ).sort("feed_id")
    if len(cache) != 6880 or cache["feed_id"].n_unique() != 6880:
        raise ValueError("Missing fixed SID policy validation reference")
    buffer = io.BytesIO()
    cache.write_parquet(buffer, compression="zstd")
    binary = buffer.getvalue()
    manifest = json.loads((sid / "verification.json").read_text())
    sid_test = hashlib.sha256((sid / "submission-sid-next-r02.parquet").read_bytes()).hexdigest()
    build = {"sid_policy_sha256": hashlib.sha256(binary).hexdigest(), "sid_test_sha256": sid_test}
    if sid_test != manifest["test"]["candidate_sha256"]:
        raise ValueError("SID output differs from the verified reference")
    sources["build.json"] = json.dumps(build, indent=2) + "\n"
    for name, source in sources.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
    script = "sources = " + repr(sources) + "\nsid_policy = " + repr(base64.b64encode(binary).decode()) + "\n" + ENTRY
    compile(script, "run.py", "exec")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.py").write_text(script)
    metadata = {
        "id": EXPERIMENT, "title": "Avito 039 Late Interaction 20261118", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": False, "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [
            "locker222/avito-full-archive-20261117/1",
            "locker222/avito-neural-full-prep-20261117/1",
            "locker222/avito-neural-full-seeds-r02-20261117/1",
            f"{manifest['kernel']}/{manifest['version']}",
        ],
    }
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": EXPERIMENT, "script_sha256": hashlib.sha256(script.encode()).hexdigest(), **build}))


if __name__ == "__main__":
    main()
