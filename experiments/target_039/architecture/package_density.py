"""Create a private Kaggle script with the frozen density classifier and paired pilot."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPERIMENT = "locker222/avito-039-density-20261118"
ENTRY = """
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

code = Path("/tmp/avito-density-code")
code.mkdir(exist_ok=True)
for name, source in sources.items():
    (code / name).write_text(source)
out = Path("/kaggle/working")
for name in ("density-protocol.json", "density-fit.json"):
    (out / name).write_text(sources[name])
hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}
(out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\\n")
os.environ.update(PYTHONPATH=str(code), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2",
                  POLARS_MAX_THREADS="2", MKL_NUM_THREADS="1")
subprocess.run([sys.executable, "-u", str(code / "kaggle_density.py")], check=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--fit", type=Path, default=Path("/tmp/avito-039-frozen-density")
    )
    args = parser.parse_args()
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
        HERE / name
        for name in (
            "assess_density.py",
            "kaggle_density.py",
            "train_density.py",
            "density-protocol.json",
            "fit_density.py",
            "domain_overlap.py",
        )
    )
    paths.extend(args.fit / name for name in ("density.txt", "density-fit.json"))
    sources = {path.name: path.read_text() for path in paths}
    model_sha = hashlib.sha256(sources["density.txt"].encode()).hexdigest()
    if json.loads(sources["density-fit.json"])["model_sha256"] != model_sha:
        raise ValueError("Domain model hash is inconsistent")
    for name, source in sources.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
    script = "sources = " + repr(sources) + "\n" + ENTRY
    compile(script, "run.py", "exec")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.py").write_text(script)
    metadata = {
        "id": EXPERIMENT,
        "title": "Avito 039 Density 20261118",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [
            "locker222/avito-full-archive-20261117/1",
            "locker222/avito-neural-full-prep-20261117/1",
            "locker222/avito-neural-full-seeds-r02-20261117/1",
        ],
    }
    (args.output / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "id": EXPERIMENT,
                "script_sha256": hashlib.sha256(script.encode()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
