"""Package the CPU aggregation of a pinned official archive and evaluation splits."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--owner", default="locker222")
    parser.add_argument("--slug", default="avito-full-item-039")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    code = (HERE / "collect.py").read_text()
    compile(code, "run.py", "exec")
    metadata = {
        "id": f"{args.owner}/{args.slug}",
        "title": "Avito full-train item priors target 039",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [
            f"{args.owner}/avito-full-archive-20261117/1",
            f"{args.owner}/avito-neural-full-prep-20261117/1",
        ],
    }
    entry = (
        "import os\n"
        'os.environ["POLARS_MAX_THREADS"] = "4"\n'
        'os.environ["OPENBLAS_NUM_THREADS"] = "1"\n'
        f"exec(compile({code!r}, __file__, 'exec'))\n"
    )
    (args.directory / "run.py").write_text(entry)
    (args.directory / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(
        json.dumps(
            {"id": metadata["id"], "sha256": hashlib.sha256(entry.encode()).hexdigest()}
        )
    )


if __name__ == "__main__":
    main()
