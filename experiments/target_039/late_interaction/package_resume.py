"""Build a private recovery kernel from the unchanged v1 Kaggle package."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from package import ENTRY

HERE = Path(__file__).resolve().parent
SLUG = "locker222/avito-039-late-interaction-resume-20261118"
DATASET = "locker222/avito-039-interaction-checkpoints-20261118"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()

    dataset_manifest = args.dataset / "late-interaction-checkpoints.json"
    manifest = json.loads(dataset_manifest.read_text())
    original_script = args.v1 / "run.py"
    if digest(original_script) != manifest["script_sha256"]:
        raise ValueError("Resume inputs do not reference the original v1 bundle")
    for entry in manifest["arms"].values():
        for key in ("production", "checkpoint"):
            if digest(args.dataset / entry[f"{key}_file"]) != entry[f"{key}_sha256"]:
                raise ValueError("Checkpoint dataset contains files outside its manifest")
    tree = ast.parse(original_script.read_text())
    sources = ast.literal_eval(tree.body[0].value)
    sidecar = ast.literal_eval(tree.body[1].value)
    sources.pop("kaggle_interaction.py")
    sources.pop("leader_stage.py")
    for name in ("train_interaction.py", "resume.py"):
        sources[name] = (HERE / name).read_text()
    build = json.loads(sources["build.json"])
    build.update(
        resume_manifest_sha256=digest(dataset_manifest),
        anchor_sha256=manifest["anchor_sha256"],
        r02_campaign_sha256=digest(args.campaign),
        source_v1_sha256=manifest["script_sha256"],
        source_dataset=DATASET,
    )
    sources["build.json"] = json.dumps(build, indent=2) + "\n"
    entry = ENTRY.replace("/tmp/avito-interaction-code", "/tmp/avito-interaction-resume-code")
    entry = entry.replace('"kaggle_interaction.py"', '"resume.py"')
    script = "sources = " + repr(sources) + "\nsid_policy = " + repr(sidecar) + "\n" + entry
    for name, content in sources.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    compile(script, "run.py", "exec")
    metadata = json.loads((args.v1 / "kernel-metadata.json").read_text())
    metadata.update(
        id=SLUG, title="Avito 039 Late Interaction Resume 20261118", dataset_sources=[DATASET],
        kernel_sources=[item for item in metadata["kernel_sources"] if "avito-full-archive" not in item],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.py").write_text(script)
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": SLUG, "script_sha256": hashlib.sha256(script.encode()).hexdigest(), **build}))


if __name__ == "__main__":
    main()
