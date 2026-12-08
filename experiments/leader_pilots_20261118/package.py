"""Bundle the frozen code and protocols in a private Kaggle script."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEPENDENCIES = ["locker222/avito-full-archive-20261117/1", "locker222/avito-neural-full-prep-20261117/1",
                "locker222/avito-neural-full-seeds-r02-20261117/1"]

RUNTIME = '''
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
code = Path("/tmp/avito-leader-code")
code.mkdir(exist_ok=True)
for name, source in sources.items():
    (code / name).write_text(source)
out = Path("/kaggle/working")
(out / "protocol.json").write_text(sources["protocol.json"])
(out / "source-hashes.json").write_text(json.dumps({k: hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}, indent=2))
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1", POLARS_MAX_THREADS="2", PYTHONPATH=str(code))
subprocess.run([sys.executable, "-u", str(code / "kaggle_job.py")], check=True)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--slug", default="avito-leader-pilots-20261118")
    args = parser.parse_args()
    paths = [ROOT / name for name in ["neural_prepare.py", "neural_stream.py", "neural_data.py", "neural_train.py",
                                      "neural_model.py", "features.py", "item_priors.py", "evaluate.py", "kaggle_neural.py"]]
    paths += [ROOT / "experiments/neural_fulltrain_20261117/compare.py",
              ROOT / "experiments/neural_hypotheses_20261117/joint_analysis.py"]
    paths += [HERE / name for name in ("continue_train.py", "assess.py", "history_aux.py", "kaggle_job.py", "protocol.json")]
    sources = {p.name: p.read_text() for p in paths}
    for name, src in sources.items():
        if name.endswith(".py"):
            compile(src, name, "exec")
    run = "sources = " + repr(sources) + "\n" + RUNTIME
    compile(run, "run.py", "exec")
    metadata = {"id": f"locker222/{args.slug}", "title": args.slug.replace("-", " ").title(),
                "code_file": "run.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": True, "enable_internet": False,
                "kernel_sources": DEPENDENCIES, "dataset_sources": [], "competition_sources": []}
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / "run.py").write_text(run)
    (args.directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"kernel": metadata["id"], "sha256": hashlib.sha256(run.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
