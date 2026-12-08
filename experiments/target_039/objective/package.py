"""Build the private Kaggle package for the r02 adaptation experiment."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPERIMENT = "locker222/avito-039-objective-20261118"
ENTRY = """
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

code = Path("/tmp/avito-objective-code")
code.mkdir(exist_ok=True)
for name, source in sources.items():
    (code / name).write_text(source)
out = Path("/kaggle/working")
(out / "protocol.json").write_text(sources["protocol.json"])
hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}
(out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\\n")
os.environ.update(PYTHONPATH=str(code), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2",
                  POLARS_MAX_THREADS="2", MKL_NUM_THREADS="1")
subprocess.run([sys.executable, "-u", str(code / "experiment.py")], check=True)
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    paths = {
        name: ROOT / name for name in (
            "kaggle_neural.py", "neural_prepare.py", "neural_model.py", "neural_train.py",
            "neural_data.py", "evaluate.py", "features.py", "item_priors.py",
        )
    }
    paths.update({
        "compare.py": ROOT / "experiments/neural_fulltrain_20261117/compare.py",
        "joint_analysis.py": ROOT / "experiments/neural_hypotheses_20261117/joint_analysis.py",
        "pilot_assess.py": ROOT / "experiments/leader_pilots_20261118/assess.py",
        "experiment.py": HERE / "experiment.py",
        "protocol.json": HERE / "protocol.json",
    })
    sources = {name: path.read_text() for name, path in paths.items()}
    for name, source in sources.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
    script = "sources = " + repr(sources) + "\n" + ENTRY
    compile(script, "run.py", "exec")
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / "run.py").write_text(script)
    metadata = {
        "id": EXPERIMENT,
        "title": "Avito 039 Objective 20261118",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [
            "locker222/avito-neural-full-prep-20261117/1",
            "locker222/avito-neural-full-seeds-r02-20261117/1",
        ],
    }
    (args.directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": EXPERIMENT, "script_sha256": hashlib.sha256(script.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
