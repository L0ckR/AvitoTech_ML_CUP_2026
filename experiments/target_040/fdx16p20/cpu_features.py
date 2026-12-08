"""Build or verify the CPU input families of the standalone recipe against its full split sizes."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from avito_ranker.data.flatten import SPLITS, read_feeds
from avito_ranker.features import names
from avito_ranker.paths import path
from .configure import RUN, UPSTREAM


FAMILIES = {
    "exposure": (names.EXPOSURE_INPUT,),
    "counts": names.POPULARITY_INPUTS[3:],
    "covisitation": names.POPULARITY_INPUTS[:3],
    "context": names.FEED_CONTEXT_INPUTS,
    "encoder": names.ENCODER_INPUTS,
    "extras": names.FINETUNE_EXTRAS,
}


def signature(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def feature_files(name):
    return {split: [path("data.feature_cache") / split / (k + ".npy") for k in FAMILIES[name]]
            for split in (("val", "test") if name == "extras" else SPLITS)}


def check(name, *, probability=None):
    if name == "exploration":
        from avito_ranker.features.exploration import ENCODING_FEEDS, TREE_FEEDS, proxy_feed_sample
        proxy = path("exploration.position_proxy")
        table = probability if probability is not None else path("exploration.probability")
        with np.load(table) as z:
            idx, prob = z["fidx"], z["p_random"]
            assert np.array_equal(idx, np.arange(len(read_feeds("train")))) and idx.shape == prob.shape
            usable = np.isfinite(prob)
            fitted = proxy_feed_sample()[:ENCODING_FEEDS + TREE_FEEDS]
            assert np.all((prob[usable] >= 0) & (prob[usable] <= 1)) and np.isnan(prob[fitted]).all()
            assert not np.isinf(prob).any()
            return dict(proxy_sha256=signature(proxy), probability_sha256=signature(table), feeds=len(idx),
                        estimated_feeds=int(usable.sum()))
    result = {}
    for split, files in feature_files(name).items():
        n = int(read_feeds(split)["M"].sum())
        entries = {}
        for file in files:
            values = np.load(file, mmap_mode="r")
            if (values.shape != (n,) or values.dtype != np.float32 or file.stat().st_size != values.offset+values.nbytes):
                raise ValueError(f"Unexpected {split} feature array {file}")
            entries[file.stem] = signature(file)
        result[split] = dict(candidates=n, sha256=entries)
    return result


def run(name, threads, imported=None):
    state = RUN / "cpu"
    state.mkdir(parents=True, exist_ok=True)
    proof = state / (name + ".json")
    with (state / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if name == "exploration" and imported is not None:
            target = path("exploration.probability")
            receipt = json.loads((imported/"exploration-complete.json").read_text())
            target.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as staged:
                candidate = Path(staged)/target.name
                shutil.copyfile(imported/"train_prandom.npz",candidate)
                verified = check(name,probability=candidate)
                expected = dict(proxy_sha256=receipt["proxy_sha256"],probability_sha256=receipt["sha256"],
                                feeds=receipt["feeds"],estimated_feeds=receipt["estimated_feeds"])
                if verified != expected:
                    raise ValueError("Downloaded exploration table differs from its source receipt or fitted proxy")
                if target.exists():
                    if signature(target)!=expected["probability_sha256"]:
                        raise ValueError("A different exploration table already occupies the configured path")
                else:
                    candidate.replace(target)
        if proof.exists():
            if json.loads(proof.read_text()) != check(name):
                raise ValueError(f"The verified {name} inputs have changed")
            return
        builder = [sys.executable, "-u", str(UPSTREAM/"scripts/02_build_features.py"), name, "--threads", str(threads)]
        if name == "context":
            if any(not f.is_file() for s, fs in feature_files(name).items() if s != "train" for f in fs):
                subprocess.run([*builder, "--splits", "val", "test"], check=True)
            if any(not f.is_file() for f in feature_files(name)["train"]):
                subprocess.run([sys.executable, "-u", "-m", "experiments.target_040.fdx16p20.context", "train"], check=True)
        elif name == "exploration":
            if not path("exploration.probability").is_file():
                if not path("exploration.position_proxy").is_file():
                    builder.append("--refit-proxy")
                subprocess.run(builder, check=True)
        elif name == "counts" and any(not f.is_file() for fs in feature_files(name).values() for f in fs):
            subprocess.run([sys.executable, "-u", "-m", "experiments.target_040.fdx16p20.counts"], check=True)
        elif name == "covisitation" and any(not f.is_file() for fs in feature_files(name).values() for f in fs):
            subprocess.run([sys.executable, "-u", "-m", "experiments.target_040.fdx16p20.covis", "build"], check=True)
        elif name == "extras" and any(not f.is_file() for fs in feature_files(name).values() for f in fs):
            subprocess.run([sys.executable, "-u", "-m", "experiments.target_040.fdx16p20.extra_inputs", "build"], check=True)
        elif any(not f.is_file() for fs in feature_files(name).values() for f in fs):
            subprocess.run(builder, check=True)
        result = check(name)
        pending = proof.with_suffix(".pending")
        pending.write_text(json.dumps(result, indent=2) + "\n")
        pending.replace(proof)
        print("verified", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("families", nargs="+", choices=[*FAMILIES, "exploration"])
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--import-exploration",type=Path,help="Directory containing the Kaggle exploration table and receipt")
    args = p.parse_args()
    if args.import_exploration and args.families != ["exploration"]:
        p.error("--import-exploration requires the single exploration family")
    for family in args.families:
        run(family, args.threads, args.import_exploration)
