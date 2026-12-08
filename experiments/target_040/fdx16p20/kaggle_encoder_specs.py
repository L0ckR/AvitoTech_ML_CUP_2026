"""Measure native batch counts and fingerprint the sparse initialization used by each encoder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tomllib

import numpy as np
import torch
from avito_ranker.features.trajectory_encoder import train


def measured_schedule(corpus, counts, offsets, splits, recipe):
    training = recipe["training"]
    data = object.__new__(train.CorpusOnGpu)
    data.lens_np = np.diff(np.load(offsets, mmap_mode="r"))
    data.sequence_split = np.load(splits, mmap_mode="r")
    data.exclude_test = corpus == "no_test"
    if data.lens_np.shape != data.sequence_split.shape:
        raise ValueError(f"Different offset and split rosters for {corpus}")
    batches = data.batches(training["token_budget"], np.random.default_rng(training["seed"]),
                           recipe["corpora"][corpus]["eval_oversampling"])
    count = np.load(counts, mmap_mode="r")
    rows = 1 + sum(int(np.count_nonzero(count[i:i+2_000_000] >= recipe["model"]["min_item_count"]))
                   for i in range(0, len(count), 2_000_000))
    return dict(id_rows=rows, logical_steps=int(len(batches)*training["epochs"]),
                epoch_batches=len(batches), epoch_sequences=sum(map(len,batches)))


def locate(inputs, corpus):
    marker = "fdx-corpus.json" if corpus in ("all","no_test") else f"fdx-{corpus}.json"
    def parent(name):
        found = list(inputs.rglob(name))
        if len(found) != 1:
            raise ValueError(f"Expected one mounted {name}, found {len(found)}")
        return found[0].parent
    folder = parent(marker)
    counts = parent("fdx-no-test-counts.json") if corpus == "no_test" else folder
    return counts/"item_cnt.npy", folder/"seq_off.npy", folder/"seq_split.npy"


def local_schedule():
    from .configure import UPSTREAM
    from .encoder_memory import host_counts
    from avito_ranker.features.trajectory_encoder.files import corpus_dir
    recipe = tomllib.loads((UPSTREAM/"configs/recipes/encoder.toml").read_text())
    result = {}
    for corpus in recipe["corpora"]:
        folder = corpus_dir(corpus)
        counts = Path(host_counts(corpus)[0].filename) if corpus == "no_test" else folder/"item_cnt.npy"
        result[corpus] = measured_schedule(corpus, counts, folder/"seq_off.npy", folder/"seq_split.npy", recipe)
        print(corpus, result[corpus], flush=True)
    if result["all"]["logical_steps"] != 7866 or result["all"]["id_rows"] != 40251464:
        raise ValueError("The migrated encoder has a different training schedule")
    return result


def fingerprint(rows, variant, recipe):
    torch.manual_seed(recipe["training"]["seed"])
    model = train.build_model(rows-1, recipe["model"], recipe["variants"][variant])
    sparse = {}
    for name, p in model.named_parameters():
        if name.startswith(("id_emb.","id_bias.")):
            array = p.detach().numpy()
            sparse[name] = dict(shape=list(array.shape),sha256=hashlib.sha256(memoryview(array).cast("B")).hexdigest())
    return sparse


def cloud():
    root = Path(os.environ["FDX_SOURCE"])
    recipe = tomllib.loads((root/"configs/recipes/encoder.toml").read_text())
    expected = json.loads((root/"encoder-schedules.json").read_text())
    primary = json.loads((root/"initial-id64.json").read_text())
    torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    models = {}
    for corpus in recipe["corpora"]:
        measured = measured_schedule(corpus,*locate(Path("/kaggle/input"),corpus),recipe)
        if measured != expected[corpus]:
            raise ValueError(f"Local and Kaggle schedules differ for {corpus}: {measured}")
        for variant in recipe["variants"]:
            model = f"{corpus}_{variant}"
            sparse = fingerprint(measured["id_rows"],variant,recipe)
            if model=="all_id64" and sparse["id_emb.weight"]["sha256"] != primary["sha256"]:
                raise ValueError("The migrated encoder has a different initial ID table")
            models[model] = dict(**measured, sparse=sparse)
            print(f"Measured {model}: {json.dumps(models[model])}",flush=True)
    record = dict(seed=recipe["training"]["seed"],torch=str(torch.__version__),models=models)
    Path("/kaggle/working/fdx-encoder-seeds.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-schedules",type=Path)
    args = parser.parse_args()
    if args.local_schedules:
        args.local_schedules.write_text(json.dumps(local_schedule(),indent=2)+"\n")
    else:
        cloud()
