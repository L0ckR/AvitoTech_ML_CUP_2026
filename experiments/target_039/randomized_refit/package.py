"""Build the private fixed-randomized-refit package without launching it."""

import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KERNEL = "locker222/avito-039-randomized-refit-20261119"
BASE_SHA = "9204d34d8d7edff62adc7303fd1a93ea73ce75da6049908d6207f47ecf5a038e"
ENTRY = """
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

code = Path("/tmp/avito-randomized-refit-code")
code.mkdir(exist_ok=True)
for name, content in sources.items():
    (code / name).write_text(content)
sidecar = base64.b64decode(sid_policy)
(code / "sid-policy.parquet").write_bytes(sidecar)
out = Path("/kaggle/working")
for name in ("build.json", "protocol.json"):
    (out / name).write_text(sources[name])
hashes = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in sources.items()}
hashes["sid-policy.parquet"] = hashlib.sha256(sidecar).hexdigest()
(out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\\n")
os.environ.update(PYTHONPATH=str(code), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2",
                  POLARS_MAX_THREADS="2", MKL_NUM_THREADS="1")
subprocess.run([sys.executable, "-u", str(code / "kaggle_refit.py")], check=True)
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for key in ("objective", "original", "prepared", "validation-impressions"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    parent = args.objective / "run.py"
    if digest(parent) != BASE_SHA or args.output.resolve() == args.objective.resolve():
        raise ValueError("Require immutable objective bundle and a separate output directory")
    sources = ast.literal_eval(ast.parse(parent.read_text()).body[0].value)
    sources.pop("experiment.py")
    for name in ("fit_refit.py", "kaggle_refit.py", "assess_refit.py", "protocol.json"):
        sources[name] = (HERE / name).read_text()
    config = json.loads(sources["protocol.json"])
    boundary = config["suffix"]["after_timestamp"]
    raw = pl.scan_parquet(sorted(args.validation_impressions.glob("*.parquet")))
    meta = raw.select("feed_id", "timestamp").collect()
    actual = (
        (meta["timestamp"] <= config["arms"]["control"]["inclusive_fit_timestamp"]).sum(),
        (meta["timestamp"] <= boundary).sum(), (meta["timestamp"] > boundary).sum(),
    )
    if actual != (7543, 12027, 2396) or meta["feed_id"].n_unique() != len(meta):
        raise ValueError("Local raw validation does not match fixed fit and heldout sets")
    rows = raw.filter(pl.col("timestamp") > boundary).select("feed_id", "item_id", "target").explode(
        "item_id", "target"
    ).sort("feed_id", "item_id").collect()
    label_hash = hashlib.sha256(np.asarray(rows.to_numpy(), dtype="<i8").tobytes()).hexdigest()
    cache = pl.read_parquet(
        ROOT / "solution/sid-next-item-20261118/per_feed.parquet",
        columns=["feed_id", "r02", "deployment_behavioral"],
    ).sort("feed_id")
    if len(cache) != 6880 or cache["feed_id"].n_unique() != 6880:
        raise ValueError("Known SID feed coverage changed")
    buffer = io.BytesIO()
    cache.write_parquet(buffer, compression="zstd")
    sidecar = buffer.getvalue()
    build = {
        "source_objective_sha256": BASE_SHA, "campaign_sha256": digest(args.original / "campaign.json"),
        "preparation_sha256": digest(args.prepared / "preparation.json"),
        "prior_map_sha256": digest(args.prepared / "prior-map.json"),
        "anchors": {str(seed): digest(args.original / f"seed-{seed}/pretrained.pt") for seed in config["seeds"]},
        "suffix_label_sha256": label_hash, "sid_policy_sha256": hashlib.sha256(sidecar).hexdigest(),
    }
    sources["build.json"] = json.dumps(build, indent=2) + "\n"
    for key, source in sources.items():
        if key.endswith(".py"):
            compile(source, key, "exec")
    script = "sources = " + repr(sources) + "\nsid_policy = " + repr(base64.b64encode(sidecar).decode()) + "\n" + ENTRY
    compile(script, "run.py", "exec")
    metadata = json.loads((args.objective / "kernel-metadata.json").read_text())
    metadata.update(id=KERNEL, title="Avito 039 Randomized Refit 20261119")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.py").write_text(script)
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": KERNEL, "sha256": hashlib.sha256(script.encode()).hexdigest(), **build}))


if __name__ == "__main__":
    main()
