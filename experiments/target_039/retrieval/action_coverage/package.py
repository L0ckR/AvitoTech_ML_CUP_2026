"""Package the private CPU audit with the pinned official archive mount."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE_SOURCE = "locker222/avito-full-archive-20261117/1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--owner", default="locker222")
    parser.add_argument("--slug", default="avito-action-coverage-039")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    code = (HERE / "collect.py").read_bytes()
    compile(code, "run.py", "exec")
    metadata = {
        "id": f"{args.owner}/{args.slug}",
        "title": args.slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [ARCHIVE_SOURCE],
    }
    (args.directory / "run.py").write_bytes(code)
    (args.directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": metadata["id"], "sha256": hashlib.sha256(code).hexdigest(), "archive": ARCHIVE_SOURCE}))


if __name__ == "__main__":
    main()
