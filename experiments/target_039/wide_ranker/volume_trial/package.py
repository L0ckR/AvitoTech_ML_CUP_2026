"""Bundle each seed of the production volume experiment for private Kaggle."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.production_coverage.package_full import ENTRY, digest

BASE = Path("/tmp/avito-width-paired-kaggle-039-v1")
MODULE = "experiments.target_039.wide_ranker.volume_trial.train"
SOURCES = (
    ROOT / "experiments/target_039/production_coverage/full_run.py",
    HERE / "train.py",
    HERE / "protocol.json",
)


def package(base, output, seed):
    source_path = base / "run.py"
    receipt = json.loads((HERE.parent / "execution.json").read_text())
    if receipt["state"] != "completed_and_independently_replayed" or digest(source_path) != receipt["script_sha256"]:
        raise ValueError("Expected the exact previous completed width package")
    assignments = ast.parse(source_path.read_text()).body
    sources, build = (ast.literal_eval(assignment.value) for assignment in assignments[:2])
    metadata = json.loads((base / "kernel-metadata.json").read_text())
    if (
        build != json.loads((base / "build.json").read_text())
        or not metadata["is_private"] or metadata["enable_internet"] or not metadata["enable_gpu"]
        or metadata["kernel_sources"] != list(build["kernel_inputs"].values())
    ):
        raise ValueError("Archived width source and pinned private Kaggle configuration differ")
    protocol = json.loads((HERE / "protocol.json").read_text())
    p, r = protocol["production"], protocol["randomized"]
    if seed not in protocol["seeds"] or len(build["source_shards"]) != p["source_shards"]:
        raise ValueError("Seed or production sources differ from the protocol")
    base_record = receipt["script_sha256"]
    del build["width_protocol"]
    build.update(
        module=MODULE, seeds=[seed], exposures=p["exposures_per_arm"], seed=seed,
        batch_size=protocol["batch_size"], r_epochs=r["passes"], protocol=protocol,
        source_width_script_sha256=base_record,
    )
    for path in SOURCES:
        sources[str(path.relative_to(ROOT))] = path.read_text(encoding="utf-8")
    for key, value in sources.items():
        if key.endswith(".py"):
            compile(value, key, "exec")
    build["sources_sha256"] = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()}
    entry = ENTRY.replace("coverage-build.json", "volume-build.json").replace(
        '"--device", "cuda",', '"--device", "cuda", "--seed", str(build["seed"]),',
    )
    if '"--seed", str(build["seed"])' not in entry:
        raise ValueError("Kaggle entry point must pass the chosen seed")
    script = f"sources = {sources!r}\nbuild = {build!r}\n" + entry
    compile(script, "run.py", "exec")
    kernel = f"locker222/avito-039-volume-{seed}-20261119"
    metadata.update(id=kernel, title=f"Avito 039 Volume {seed} 20261119")
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.py").write_text(script, encoding="utf-8")
    (output / "build.json").write_text(json.dumps(build, indent=2) + "\n")
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"kernel": kernel, "script_sha256": digest(output / "run.py"), "modules": len(sources)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    print(json.dumps(package(args.base, args.output, args.seed)))
