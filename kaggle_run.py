"""Package a private Kaggle script from the current repository sources."""

import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--prepared", help="Kaggle notebook owner/slug with prepared features")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("stage", choices=["prepare", "train"])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.slug):
        parser.error("--slug must have lowercase letters, numbers and dashes")
    if (args.stage == "train") != bool(args.prepared):
        parser.error("Supply --prepared for train only")

    root = Path(__file__).resolve().parent
    modules = ["prepare.py", "features.py"] if args.stage == "prepare" else ["train.py", "evaluate.py", "item_priors.py"]
    sources = {name: (root / name).read_text() for name in modules}
    config = {
        "id": f"{args.owner}/{args.slug}",
        "title": args.slug.replace("-", " ").title(),
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": args.gpu,
        "enable_internet": args.stage == "prepare",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [args.prepared] if args.prepared else [],
    }
    script = f"""import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", POLARS_MAX_THREADS="4")
stage = {args.stage!r}
options = {args.args!r}
sources = {sources!r}
working = Path('/kaggle/working')
if stage == 'prepare':
    options += ['--output', str(working / 'features')]
else:
    manifest, = Path('/kaggle/input').rglob('preparation.json')
    options += ['--data', str(manifest.parent), '--output', str(working / 'run')]
with TemporaryDirectory() as directory:
    for name, source in sources.items():
        (Path(directory) / name).write_text(source)
    subprocess.run([sys.executable, '-u', str(Path(directory) / (stage + '.py')), *options], check=True)
"""
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / "kernel-metadata.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.directory / "run.py").write_text(script)


if __name__ == "__main__":
    main()
