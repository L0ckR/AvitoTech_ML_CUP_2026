"""Build the private Kaggle script for the paired behavioral SID pilot."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / "sid_pilot_20261118"
SLUG = "avito-sid-next-item-20261118"
DEPENDENCIES = (
    "avito-full-archive-20261117",
    "avito-neural-full-prep-20261117",
    "avito-neural-full-seeds-r02-20261117",
    "avito-sid-prefix-pilot-20261118",
)


def sources():
    files = {
        name: ROOT / name for name in (
            "kaggle_neural.py", "neural_prepare.py", "features.py", "item_priors.py",
            "neural_data.py", "neural_model.py", "neural_train.py", "evaluate.py",
        )
    }
    files.update({name: OLD / name for name in ("run_arm.py", "sid_model.py", "sid_data.py")})
    files.update({name: HERE / name for name in (
        "runner.py", "pretrain.py", "kaggle_job.py", "assess_next.py", "protocol.json",
    )})
    files.update({
        "pilot_stage.py": HERE.parent / "leader_pilots_20261118/kaggle_job.py",
        "pilot_assess.py": HERE.parent / "leader_pilots_20261118/assess.py",
        "joint_analysis.py": HERE.parent / "neural_hypotheses_20261117/joint_analysis.py",
        "compare.py": HERE.parent / "neural_fulltrain_20261117/compare.py",
        "quantize.py": ROOT / "research/semantic_ids_20261118/quantize.py",
    })
    return {name: path.read_text() for name, path in files.items()}


ENTRY = """
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

code = Path("/tmp/avito-next-item-code")
code.mkdir(exist_ok=True)
out = Path("/kaggle/working")
for name, source in sources.items():
    (code / name).write_text(source)
(out / "protocol.json").write_text(sources["protocol.json"])
hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}
(out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\\n")
os.environ.update(OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", POLARS_MAX_THREADS="2",
                  MKL_NUM_THREADS="1", PYTHONPATH=str(code))
subprocess.run([sys.executable, "-u", str(code / "kaggle_job.py")], check=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--slug", default=SLUG)
    args = parser.parse_args()
    content = sources()
    for name, value in content.items():
        if name.endswith(".py"):
            compile(value, name, "exec")
    json.loads(content["protocol.json"])
    script = "sources=" + repr(content) + "\n" + ENTRY
    compile(script, "run.py", "exec")
    metadata = {
        "id": f"locker222/{args.slug}", "title": args.slug.replace("-", " ").title(),
        "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True,
        "enable_internet": False, "enable_gpu": True, "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [f"locker222/{name}/1" for name in DEPENDENCIES],
    }
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / "run.py").write_text(script)
    (args.directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": metadata["id"], "script_sha256": hashlib.sha256(script.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
