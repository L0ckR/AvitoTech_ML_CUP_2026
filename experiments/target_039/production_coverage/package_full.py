"""Bundle the paired production continuation from pinned private Kaggle outputs."""

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODULE = "experiments.target_039.production_coverage.full_run"
SLUG = "locker222/avito-039-production-coverage-20261119"
OUTPUTS = Path("/tmp/avito-fulltrain/results")
INVENTORY = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
SID_PATH = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
SID_SHA256 = "eeae973dcdc50fa39819dd014849b4021fd5f52f6f5642fd79b90d62ed383108"
KERNEL_INPUTS = {
    "archive": "locker222/avito-full-archive-20261117/1",
    "prepared": "locker222/avito-neural-full-prep-20261117/1",
    "r02": "locker222/avito-neural-full-seeds-r02-20261117/1",
    "sid": "locker222/avito-sid-next-item-20261118/1",
}
SEEDS = (666, 42)
EXPOSURES = 65_536
BATCH_SIZE = 64
R_EPOCHS = 4
SOURCE_FILES = (
    "evaluate.py",
    "features.py",
    "item_priors.py",
    "neural_data.py",
    "neural_model.py",
    "neural_prepare.py",
    "neural_stream.py",
    "neural_train.py",
    "experiments/neural_fulltrain_20261117/compare.py",
    *(str(HERE.relative_to(ROOT) / f"{name}.py") for name in
      ("full_run", "full_stage", "full_compare", "near_natural", "plan")),
)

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


def mount_file(inputs, reference, relative):
    owner, notebook, _ = reference.split("/")
    locations = [
        inputs / "notebooks" / owner / notebook / relative,
        inputs / notebook / relative,
    ]
    found = {path.resolve() for path in locations if path.is_file()}
    if len(found) != 1:
        raise ValueError(f"Expected one mounted {reference}/{relative}, found {found}")
    return found.pop()


def main():
    cli = argparse.ArgumentParser(description="Start the fixed paired production continuation")
    cli.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    cli.add_argument("--working", type=Path, default=Path("/kaggle/working"))
    cli.add_argument("--audit-only", action="store_true")
    args = cli.parse_args()
    args.working.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, record in build["mounts"].items():
        reference = build["kernel_inputs"][record["kernel"]]
        path = mount_file(args.inputs, reference, record["file"])
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Incorrect pinned size for {name}")
        if "sha256" in record and digest(path) != record["sha256"]:
            raise ValueError(f"Incorrect pinned SHA-256 for {name}")
        paths[name] = path

    for name, source in sources.items():
        if hashlib.sha256(source.encode("utf-8")).hexdigest() != build["sources_sha256"][name]:
            raise ValueError(f"Bundled source hash differs for {name}")
    metadata = {
        "state": "verified_mounts", **build, "resolved_mounts": {k: str(v) for k, v in paths.items()},
    }
    receipt = args.working / "coverage-build.json"
    partial = receipt.with_suffix(".json.partial")
    partial.write_text(json.dumps(metadata, indent=2) + "\\n")
    partial.replace(receipt)
    print(json.dumps({"state": metadata["state"], "source_shards": len(build["source_shards"])}), flush=True)
    if args.audit_only:
        return

    with TemporaryDirectory(prefix="avito-coverage-code-") as packed, \\
            TemporaryDirectory(prefix="avito-coverage-stage-") as scratch:
        code = Path(packed)
        for name, source in sources.items():
            target = code / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
        parts = code / "source-shards.json"
        parts.write_text(json.dumps(build["source_shards"]) + "\\n")
        environment = dict(
            os.environ, PYTHONPATH=str(code), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="4",
            POLARS_MAX_THREADS="4", MKL_NUM_THREADS="1",
        )
        command = [
            sys.executable, "-u", "-m", build["module"], "--archive", str(paths["archive"]),
            "--prepared", str(paths["preparation"].parent), "--r02", str(paths["campaign"].parent),
            "--sid", str(paths["sid"]), "--parts", str(parts), "--work", scratch,
            "--output", str(args.working.resolve()), "--exposures", str(build["exposures"]),
            "--batch-size", str(build["batch_size"]), "--r-epochs", str(build["r_epochs"]),
            "--device", "cuda",
        ]
        subprocess.run(command, cwd=code, env=environment, check=True)


if __name__ == "__main__":
    main()
"""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mount_record(kernel, relative, path):
    return {"kernel": kernel, "file": relative, "bytes": path.stat().st_size, "sha256": digest(path)}


def source_parts(inventory_path, preparation):
    inventory = json.loads(inventory_path.read_text())
    official = {Path(record["path"]).name: record for record in preparation["files"]
                if record["path"].startswith("train/impressions/")}
    if (len(inventory) != 62 or len(official) != 512 or not inventory.keys() <= official.keys()
            or any(record["crc32"] != official[name]["crc32"] for name, record in inventory.items())):
        raise ValueError("Expected the 62 checked production shards from the official preparation")
    return sorted(inventory)


def pinned_mounts(archive_receipt, prepared, original, sid):
    archive = json.loads(archive_receipt.read_text())
    preparation_path = prepared / "preparation.json"
    preparation = json.loads(preparation_path.read_text())
    campaign = json.loads((original / "campaign.json").read_text())
    if (archive["state"] != "completed" or archive["shards"] != {"train":512, "val":64, "test":64}
            or archive["all_members_crc_verified"] is not True or archive["bytes"] != preparation["archive_bytes"]
            or preparation["state"] != "completed" or campaign["state"] != "completed"
            or campaign["pretraining_epochs"] != 1 or not set(SEEDS) <= set(campaign["seeds"])
            or digest(sid) != SID_SHA256):
        raise ValueError("Archive, prepared data, seed campaign or SID fixture differs from the pinned experiment")
    mounts = {
        "archive": {"kernel": "archive", "file": "competition.zip", "bytes": archive["bytes"]},
        "archive_receipt": mount_record("archive", "archive.json", archive_receipt),
        "preparation": mount_record("prepared", "prepared/preparation.json", preparation_path),
        "prior_map": mount_record("prepared", "prepared/prior-map.json", prepared / "prior-map.json"),
        "campaign": mount_record("r02", "campaign.json", original / "campaign.json"),
        "ensemble": mount_record("r02", "ensemble-validation.parquet", original / "ensemble-validation.parquet"),
        "sid": mount_record("sid", "comparison/per_feed.parquet", sid),
    }
    for seed in SEEDS:
        directory = original / f"seed-{seed}"
        run = json.loads((directory / "run.json").read_text())
        if run["state"] != "completed" or run["config"]["seed"] != seed or len(run["pretraining"]["parts"]) != 512:
            raise ValueError(f"Seed {seed} must have completed one official pass before continuation")
        for name in ("pretrain-last.pt", "pretrained.pt", "run.json"):
            mounts[f"seed-{seed}/{name}"] = mount_record("r02", f"seed-{seed}/{name}", directory / name)
    return mounts, preparation, archive["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepared", type=Path, default=OUTPUTS / "prepare-r01/prepared")
    parser.add_argument("--r02", type=Path, default=OUTPUTS / "train-r02")
    parser.add_argument("--archive-receipt", type=Path, default=OUTPUTS / "cache-r01/archive.json")
    parser.add_argument("--sid", type=Path, default=SID_PATH)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    args = parser.parse_args()
    mounts, preparation, archive_sha = pinned_mounts(args.archive_receipt, args.prepared, args.r02, args.sid)
    parts = source_parts(args.inventory, preparation)
    sources = {name: (ROOT / name).read_text(encoding="utf-8") for name in SOURCE_FILES}
    for name, source in sources.items():
        compile(source, name, "exec")
    build = {
        "module": MODULE, "kernel_inputs": KERNEL_INPUTS, "mounts": mounts,
        "archive_sha256_recorded_at_source": archive_sha,
        "seeds": list(SEEDS), "exposures": EXPOSURES, "batch_size": BATCH_SIZE, "r_epochs": R_EPOCHS,
        "source_shards": parts, "inventory_sha256": digest(args.inventory),
        "sources_sha256": {name: hashlib.sha256(source.encode("utf-8")).hexdigest() for name, source in sources.items()},
    }
    script = f"sources = {sources!r}\nbuild = {build!r}\n" + ENTRY
    compile(script, "run.py", "exec")
    metadata = {
        "id": SLUG, "title": "Avito 039 Production Coverage 20261119",
        "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": False,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": list(KERNEL_INPUTS.values()),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.py").write_text(script, encoding="utf-8")
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "build.json").write_text(json.dumps(build, indent=2) + "\n")
    print(json.dumps({"kernel": SLUG, "script_sha256": digest(args.output / "run.py"),
                      "source_shards": len(parts), "source_modules": len(sources)}))


if __name__ == "__main__":
    main()
