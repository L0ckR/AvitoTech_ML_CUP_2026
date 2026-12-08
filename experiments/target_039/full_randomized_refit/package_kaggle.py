"""Prepare a self-contained Kaggle script using the mounted historical SID artifact."""

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLUG = "locker222/avito-039-full-randomized-refit-20261119"
SID_MOUNT = "locker222/avito-039-late-interaction-resume-20261118/1"
SID_ARTIFACT = "comparison/submission-event-interaction-keep-sid-broad.parquet"
SID_MOUNT_SHA = "d84243e7a9cf3fcd96e285382caa18c1120a08bf9c08f89131b3e92256068258"
ENTRY = """
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory(prefix="avito-full-randomized-code-") as directory:
    code = Path(directory)
    for name, source in sources.items():
        (code / name).write_text(source)
    pythonpath = os.pathsep.join(filter(None, (directory, os.environ.get("PYTHONPATH"))))
    env = dict(os.environ, PYTHONPATH=pythonpath, POLARS_MAX_THREADS="2", OPENBLAS_NUM_THREADS="2",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-u", str(code / "kaggle_full.py"), *sys.argv[1:]], env=env, check=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name in ("flat", "paired", "local-sid-mount", "template"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.flat.resolve()))
    from compare import checked_scores, digest
    from refit_full import test_keys
    from kaggle_full import sid_gate_digest

    build = json.loads((args.flat / "build.json").read_text())
    audit = json.loads((args.flat / "verification/verification.json").read_text())
    if audit["state"] != "prepared_and_cpu_verified" or audit["build_sha256"] != digest(args.flat / "build.json"):
        raise ValueError("Expected CPU-verified flat package")
    if digest(args.local_sid_mount) != SID_MOUNT_SHA or digest(args.template) != build["template_sha256"]:
        raise ValueError("Expected pinned Kaggle keep-SID artifact and original test template")
    published = args.flat / build["sid_file"]
    if digest(published) != build["sid_sha256"]:
        raise ValueError("Local public SID bytes differ from the published artifact")
    keys = test_keys(args.template)
    selected, rows = sid_gate_digest(keys, checked_scores(published, keys)["score"].to_numpy())
    if sid_gate_digest(keys, checked_scores(args.local_sid_mount, keys)["score"].to_numpy()) != (selected, rows):
        raise ValueError("Kaggle keep-SID source does not reproduce the selected public scores")

    parent = args.paired / "run.py"
    if digest(parent) != build["paired_source_sha256"]:
        raise ValueError("Expected the original paired source package")
    inherited = ast.literal_eval(ast.parse(parent.read_text()).body[0].value)
    sources = {}
    for name, sha in build["sources_sha256"].items():
        if digest(args.flat / name) != sha:
            raise ValueError(f"Changed CPU-smoked source {name}")
        sources[name] = (args.flat / name).read_text()
    sources["kaggle_neural.py"] = inherited["kaggle_neural.py"]
    sources["kaggle_full.py"] = (HERE / "kaggle_full.py").read_text()
    metadata = json.loads((args.paired / "kernel-metadata.json").read_text())
    prepared, anchors = metadata["kernel_sources"]
    if (prepared, anchors) != (
        "locker222/avito-neural-full-prep-20261117/1", "locker222/avito-neural-full-seeds-r02-20261117/1"
    ):
        raise ValueError("Expected the fixed original prepared data and anchors")
    build.update(
        published_sid_sha256=build["sid_sha256"], published_sid_gate_sha256=selected,
        published_sid_gate_rows=rows, sid_sha256=SID_MOUNT_SHA, sid_file=Path(SID_ARTIFACT).name,
        kernel_inputs={"prepared": prepared, "anchors": anchors, "sid": SID_MOUNT, "sid_artifact": SID_ARTIFACT},
        sources_sha256={name: hashlib.sha256(code.encode()).hexdigest() for name, code in sources.items()},
    )
    sources["build.json"] = json.dumps(build, indent=2) + "\n"
    for name, code in sources.items():
        if name.endswith(".py"):
            compile(code, name, "exec")
    script = "sources = " + repr(sources) + "\n" + ENTRY
    compile(script, "run.py", "exec")
    metadata.update(id=SLUG, title="Avito 039 Full Randomized Refit 20261119",
                    kernel_sources=[prepared, anchors, SID_MOUNT])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.py").write_text(script)
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"kernel": SLUG, "script_sha256": digest(args.output / "run.py"), **build}))


if __name__ == "__main__":
    main()
