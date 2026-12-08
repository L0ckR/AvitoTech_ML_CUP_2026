"""Build the seed-42 replication with the immutable v1 experiment as its base."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from package import ENTRY

HERE = Path(__file__).resolve().parent
SEED = 42
KERNEL = "locker222/avito-039-late-interaction-seed42-20261118"
SOURCE_SHA = "2d232ad94f9217364f23f8bc712195b9cd39a9ea21bc2d68dfc7096d24205697"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name in ("v1", "original", "prepared"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    original = args.v1 / "run.py"
    if digest(original) != SOURCE_SHA:
        raise ValueError("The original v1 late-interaction package is required")
    tree = ast.parse(original.read_text())
    sources = ast.literal_eval(tree.body[0].value)
    sid_policy = ast.literal_eval(tree.body[1].value)
    for name in ("train_interaction.py", "kaggle_interaction.py"):
        sources[name] = (HERE / name).read_text()
    sources["train_joint.py"] = (HERE.parent / "joint_training/train_joint.py").read_text()
    checkpoint = args.original / f"seed-{SEED}/pretrained.pt"
    source_run = checkpoint.parent / "run.json"
    run = json.loads(source_run.read_text())
    if run["config"]["seed"] != SEED or run["pretraining"]["position_upper_bounds"] != [0, 2, 4, 9, 19, 39, 79, 159]:
        raise ValueError("Expected the archived seed-42 production run")
    config = json.loads(sources["build.json"])
    config.update(
        seed=SEED, source_v1_sha256=SOURCE_SHA, anchor_sha256=digest(checkpoint), anchor_run_sha256=digest(source_run),
        r02_campaign_sha256=digest(args.original / "campaign.json"),
        preparation_sha256=digest(args.prepared / "preparation.json"), prior_map_sha256=digest(args.prepared / "prior-map.json"),
    )
    protocol = json.loads(sources["protocol.json"])
    protocol.update(
        id="late-interaction-039-seed42", seed=SEED,
        source_checkpoint="locker222/avito-neural-full-seeds-r02-20261117/1/seed-42/pretrained.pt",
        replication_of="late-interaction-039",
    )
    protocol["matched_production"]["position_offsets"] = "r02 seed 42 production offsets, trainable in both arms"
    sources["build.json"] = json.dumps(config, indent=2) + "\n"
    sources["protocol.json"] = json.dumps(protocol, indent=2) + "\n"
    for name, source in sources.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
    entry = ENTRY.replace("/tmp/avito-interaction-code", "/tmp/avito-interaction-seed42-code")
    script = "sources = " + repr(sources) + "\nsid_policy = " + repr(sid_policy) + "\n" + entry
    compile(script, "run.py", "exec")
    metadata = json.loads((args.v1 / "kernel-metadata.json").read_text())
    metadata.update(id=KERNEL, title="Avito 039 Late Interaction Seed 42 20261118")
    if args.output.resolve() == args.v1.resolve():
        raise ValueError("Replication output must differ from immutable v1 package")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.py").write_text(script)
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": KERNEL, "script_sha256": hashlib.sha256(script.encode()).hexdigest(), **config}))


if __name__ == "__main__":
    main()
