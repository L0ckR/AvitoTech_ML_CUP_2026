"""Derive the extended private pilot from the previously verified r02 bundle."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_SHA = "dd7c8f4382103cfbfb05bcbb4045e4555bd96fe48a1e9cf1b07f53e979b18e14"
KERNEL = "locker222/avito-039-refit-pass-budget-20261119"
ENTRY = """
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

code = Path("/tmp/avito-refit-pass-budget-code")
code.mkdir(exist_ok=True)
for name, content in sources.items():
    (code / name).write_text(content)
out = Path("/kaggle/working")
for name in ("build.json", "protocol.json"):
    (out / name).write_text(sources[name])
hashes = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in sources.items()}
(out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\\n")
os.environ.update(PYTHONPATH=str(code), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2",
                  POLARS_MAX_THREADS="2", MKL_NUM_THREADS="1")
subprocess.run([sys.executable, "-u", str(code / "measure.py"), "--kaggle"], check=True)
"""


def package(base, output):
    old = (base / "run.py").read_bytes()
    if hashlib.sha256(old).hexdigest() != BASE_SHA:
        raise ValueError("Expected the immutable software bundle from the previous randomized pilot")
    sources = ast.literal_eval(ast.parse(old).body[0].value)
    del sources["kaggle_refit.py"]
    paths = (
        HERE / "measure.py", HERE / "protocol.json",
        HERE.parent / "randomized_refit/fit_refit.py",
    )
    for path in paths:
        sources[path.name] = path.read_text()
    script = "sources = " + repr(sources) + "\n" + ENTRY
    compile(script, "run.py", "exec")
    for name, source in sources.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
    metadata = json.loads((base / "kernel-metadata.json").read_text())
    metadata.update(id=KERNEL, title="Avito 039 Refit Pass Budget 20261119")
    if (not metadata["is_private"] or not metadata["enable_gpu"] or metadata["enable_internet"]):
        raise ValueError("The pilot uses only existing private Kaggle sources")
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.py").write_text(script)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"id": KERNEL, "script_sha256": hashlib.sha256(script.encode()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.base, args.output)))
