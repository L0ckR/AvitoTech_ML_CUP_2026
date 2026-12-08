"""Build the randomized-stability private Kaggle session from the immutable resume bundle."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL = "locker222/avito-039-randomized-stability-20261118"
RESUME_SHA = "e46db8bc4f4799c9a475cea3d85b9490c1634db0edb04511dad59e54a3a28845"
ENTRY = """
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

code = Path("/tmp/avito-randomized-stability-code")
code.mkdir(exist_ok=True)
for name, source in sources.items():
    (code / name).write_text(source)
out = Path("/kaggle/working")
for name in ("build.json", "protocol.json"):
    (out / name).write_text(sources[name])
hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}
(out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\\n")
os.environ.update(PYTHONPATH=str(code), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2",
                  POLARS_MAX_THREADS="2", MKL_NUM_THREADS="1")
subprocess.run([sys.executable, "-u", str(code / "kaggle_stability.py")], check=True)
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for key in ("resume-bundle", "data", "prepared"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    resumed = args.resume_bundle / "run.py"
    if digest(resumed) != RESUME_SHA or args.output.resolve() == args.resume_bundle.resolve():
        raise ValueError("Need the immutable resume bundle and a new output directory")
    sources = ast.literal_eval(ast.parse(resumed.read_text()).body[0].value)
    build = json.loads(sources["build.json"])
    manifest = args.data / "late-interaction-checkpoints.json"
    if digest(manifest) != build["resume_manifest_sha256"]:
        raise ValueError("Checkpoint inputs must match the completed resume campaign")
    manifest_contents = json.loads(manifest.read_text())
    for arm in manifest_contents["arms"].values():
        for key in ("checkpoint", "production"):
            if digest(args.data / arm[f"{key}_file"]) != arm[f"{key}_sha256"]:
                raise ValueError("Recovered data file differs from its source digest")
    build.pop("sid_test_sha256")
    build.pop("sid_policy_sha256")
    build.update(
        source_resume_sha256=RESUME_SHA,
        preparation_sha256=digest(args.prepared / "preparation.json"),
        prior_map_sha256=digest(args.prepared / "prior-map.json"),
    )
    sources["build.json"] = json.dumps(build, indent=2) + "\n"
    for name in ("train_stability.py", "kaggle_stability.py", "assess_stability.py", "protocol.json"):
        sources[name] = (HERE / name).read_text()
    for name, content in sources.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    script = "sources = " + repr(sources) + "\n" + ENTRY
    compile(script, "run.py", "exec")
    metadata = json.loads((args.resume_bundle / "kernel-metadata.json").read_text())
    metadata.update(
        id=KERNEL, title="Avito 039 Randomized Stability 20261118",
        kernel_sources=[item for item in metadata["kernel_sources"] if "avito-sid-next-item" not in item],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.py").write_text(script)
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": KERNEL, "script_sha256": hashlib.sha256(script.encode()).hexdigest(), **build}))


if __name__ == "__main__":
    main()
