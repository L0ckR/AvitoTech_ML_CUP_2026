"""Build flat local sources with independently pinned inputs and no launch metadata."""

import argparse
import ast
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAIRED_SHA = "dd7c8f4382103cfbfb05bcbb4045e4555bd96fe48a1e9cf1b07f53e979b18e14"
MODULES = ("compare", "evaluate", "features", "fit_refit", "item_priors", "neural_data",
           "neural_model", "neural_prepare", "neural_train")
KEYS = ["feed_id", "item_id"]
SEEDS = (666, 42, 2026)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for key in ("paired", "original", "preparation", "val-impressions", "test-impressions", "template"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((HERE / "protocol.json").read_text())
    parent = args.paired / "run.py"
    if sha256(parent) != PAIRED_SHA:
        raise ValueError("Expected the already verified paired refit bundle")
    bundled = ast.literal_eval(ast.parse(parent.read_text()).body[0].value)
    sources = {f"{name}.py": bundled[f"{name}.py"] for name in MODULES}
    for name in ("refit_full.py", "verify.py", "protocol.json"):
        sources[name] = (HERE / name).read_text()
    for name, source in sources.items():
        if name.endswith(".py"):
            compile(source, name, "exec")

    preparation = json.loads(args.preparation.read_text())
    campaign = json.loads((args.original / "campaign.json").read_text())
    raw = pl.scan_parquet(sorted(args.val_impressions.glob("*.parquet")))
    labels = raw.select(*KEYS, "target").explode("item_id", "target").sort(KEYS).collect()
    meta = raw.select("feed_id").collect()
    sizes = {"val": (len(meta), len(labels)), "test": (28_595, 2_904_806)}
    if (
        sizes["val"] != (14_423, 1_389_971) or meta["feed_id"].n_unique() != len(meta)
        or labels.select(pl.struct(KEYS).n_unique()).item() != len(labels)
        or not labels["target"].is_in([0, 1]).fill_null(False).all()
        or preparation["state"] != "completed" or campaign["state"] != "completed"
        or tuple(campaign["seeds"]) != SEEDS or protocol["training"]["seeds"] != list(SEEDS)
        or any((preparation["splits"][name]["feeds"], preparation["splits"][name]["candidates"]) != size
               for name, size in sizes.items())
    ):
        raise ValueError("Expected the original r02 labeled random data and completed three-seed archive")
    expected = pl.read_parquet(args.template, columns=KEYS).sort(KEYS)
    raw_test = (
        pl.scan_parquet(sorted(args.test_impressions.glob("*.parquet"))).select(*KEYS).explode("item_id")
        .sort(KEYS).collect()
    )
    if not raw_test.cast(expected.schema).equals(expected) or len(expected) != sizes["test"][1]:
        raise ValueError("Official template differs from the actual test impressions")
    receipt = (ROOT / "experiments/sid_next_item/segments/public-result-51-119.json")
    sid_receipt = json.loads(receipt.read_text())
    sid = ROOT / sid_receipt["local_artifact"]
    if sid_receipt["status"] != "Success" or sha256(sid) != sid_receipt["local_sha256"]:
        raise ValueError("Public SID file failed the receipt hash")

    train_shas, predictions = {}, {}
    for seed in SEEDS:
        directory = args.original / f"seed-{seed}"
        run = json.loads((directory / "run.json").read_text())
        if run["state"] != "completed" or run["config"]["seed"] != seed or len(run["pretraining"]["parts"]) != 512:
            raise ValueError(f"Unexpected original r02 run for seed {seed}")
        train_shas[str(seed)] = sha256(directory / "pretrained.pt")
        predictions[str(seed)] = sha256(directory / "submission.parquet")
    build = {
        "state": "prepared", "paired_source_sha256": PAIRED_SHA,
        "protocol_sha256": sha256(HERE / "protocol.json"), "sources_sha256": {
            name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()
        },
        "anchor_campaign_sha256": sha256(args.original / "campaign.json"),
        "preparation_sha256": sha256(args.preparation),
        "prior_sha256": preparation["prior_map"]["tables"][0]["sha256"],
        "fit_label_sha256": hashlib.sha256(np.asarray(labels.to_numpy(), dtype="<i8").tobytes()).hexdigest(),
        "template_sha256": sha256(args.template), "sid_sha256": sid_receipt["local_sha256"], "sid_file": sid.name,
        "sid_receipt_sha256": sha256(receipt), "anchors": train_shas, "fixture_predictions": predictions,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        (args.output / name).write_text(source)
    shutil.copyfile(sid, args.output / sid.name)
    output = args.output / "build.json"
    output.write_text(json.dumps(build, indent=2) + "\n")
    print(json.dumps({"build": str(output), "sha256": sha256(output), "state": "prepared"}))


if __name__ == "__main__":
    main()
