"""Bundle the width trial with the previous verified production coverage pipeline."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.target_039.production_coverage.package_full import ENTRY, digest, mount_record

BASE = Path("/tmp/avito-production-coverage-kaggle-039")
PRIOR = Path("/tmp/avito-coverage-delta-data/priors/item_priors.parquet")
PRIOR_SHA = "8196fe48d75732ddf907925ce04c15af8fcd2716d2905d8923affb5e7816fee2"
BASE_SHA = "629b34359a8d8be151e92203f47af4f855132cf12385ab9f6abb034623fa6295"
KERNEL = "locker222/avito-039-width-paired-20261119"
MODULE = "experiments.target_039.wide_ranker.train_pair"


def package(base, output):
    old = base / "run.py"
    if digest(old) != BASE_SHA:
        raise ValueError("Expected the exact preceding, successful coverage package")
    assignments = ast.parse(old.read_text()).body
    sources, build = (ast.literal_eval(assignment.value) for assignment in assignments[:2])
    if build != json.loads((base / "build.json").read_text()):
        raise ValueError("Archived script and original coverage manifest disagree")
    metadata = json.loads((base / "kernel-metadata.json").read_text())
    if (
        not metadata["is_private"] or not metadata["enable_gpu"] or metadata["enable_internet"]
        or metadata["kernel_sources"] != list(build["kernel_inputs"].values())
        or digest(PRIOR) != PRIOR_SHA
    ):
        raise ValueError("Expected the same private mounts and exact prepared priors")
    protocol = json.loads((HERE / "protocol.json").read_text())
    build["mounts"]["default_prior"] = mount_record("prepared", "prepared/priors/item_priors.parquet", PRIOR)
    if (
        build["seeds"] != protocol["seeds"] or build["exposures"] != protocol["production"]["unique_feeds"]
        or build["batch_size"] != protocol["batch_size"] or len(build["source_shards"]) != 62
    ):
        raise ValueError("The proposed comparison differs from the verified production coverage schedule")
    build.update(
        module=MODULE, r_epochs=protocol["randomized"]["passes"],
        source_coverage_script_sha256=BASE_SHA, width_protocol=protocol,
    )
    for name in ("grow_checkpoint.py", "train_pair.py", "protocol.json"):
        path = HERE / name
        sources[str(path.relative_to(ROOT))] = path.read_text()
    build["sources_sha256"] = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()}
    for name, value in sources.items():
        if name.endswith(".py"):
            compile(value, name, "exec")
    entry = ENTRY.replace("coverage-build.json", "width-build.json")
    script = f"sources = {sources!r}\nbuild = {build!r}\n" + entry
    compile(script, "run.py", "exec")
    metadata.update(id=KERNEL, title="Avito 039 Width Paired 20261119")
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.py").write_text(script)
    (output / "build.json").write_text(json.dumps(build, indent=2) + "\n")
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"kernel": KERNEL, "script_sha256": digest(output / "run.py"), "modules": len(sources)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    print(json.dumps(package(args.base, args.output)))
