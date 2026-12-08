"""Train a released encoder from its native seed and keep every remote segment mountable."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic
import tomllib

import torch
from avito_ranker.features.trajectory_encoder import train

from .encoder_resume import NATIVE_SHA, SPARSE_PREFIXES
from .kaggle_encoder import (DeltaSnapshots, corpus_files, extend_chain, fit_segment,
                             gpu_device, mapped, marker, write_record)
from .storage import digest, load_verified_tensor


def check_seed(model, expected):
    sparse = {n:p for n,p in model.named_parameters() if n.startswith(SPARSE_PREFIXES)}
    if set(sparse) != set(expected):
        raise ValueError("Unexpected sparse parameter names in fresh encoder")
    for name, p in sparse.items():
        array = p.detach().cpu().numpy()
        if list(array.shape) != expected[name]["shape"] or (
                hashlib.sha256(memoryview(array).cast("B")).hexdigest() != expected[name]["sha256"]):
            raise ValueError(f"Wrong native initialization for {name}")


class ColdSnapshots(DeltaSnapshots):
    def restore(self, model, dense, sparse, device, total):
        base = json.loads(self.chain[0].read_text())
        if base["logical_steps"] != total:
            raise ValueError("Native batch count differs from the pinned corpus schedule")
        check_seed(model, base["sparse"])
        return super().restore(model, dense, sparse, device, total)

    def after_step(self, step, model, dense, sparse, device, total):
        super().after_step(step, model, dense, sparse, device, total)
        if step == total:
            # ID128 can exceed the hosted output limit as a single checkpoint. Earlier
            # segments already hold the other rows, including both sparse-Adam moments.
            params = {n:p for n,p in model.named_parameters() if n.startswith(SPARSE_PREFIXES)}
            self.writer.visited = self.visited
            self.writer.save(step, model, dense, sparse, device, params)
            self.last_saved = step
            self.publish_latest()


def restore_weights(model, chain):
    """Restore native weights on CPU without allocating sparse optimizer moments for scoring."""
    base = json.loads(chain[0].read_text())
    check_seed(model,base["sparse"])
    if len(chain) < 2:
        raise ValueError("Missing trained encoder weights")
    final = json.loads(chain[-1].read_text())
    if final["step"] != base["logical_steps"]:
        raise ValueError("Incomplete encoder")
    return overlay_weights(model,chain[1:],base["identity"])


def overlay_weights(model, pointers, identity):
    """Apply the saved sparse rows in order and restore the last dense parameter state."""
    if not pointers:
        raise ValueError("No trained checkpoint to overlay")
    sparse = {n:p for n,p in model.named_parameters() if n.startswith(SPARSE_PREFIXES)}
    for pointer in pointers:
        record = json.loads(pointer.read_text())
        if record["identity"] != identity or set(record["sparse"]) != set(sparse):
            raise ValueError("Incompatible trained weights")
        folder = pointer.parent/f"step-{record['step']}"
        with torch.no_grad():
            for name,p in sparse.items():
                for file in record["sparse"][name]["chunks"]:
                    block = load_verified_tensor(folder/file,record["sha256"][file])
                    p.index_copy_(0,block["row"],block["weight"])
    dense = load_verified_tensor(folder/"dense.pt",record["sha256"]["dense.pt"])["model"]
    missing, unexpected = model.load_state_dict(dense,strict=False)
    if set(missing) != set(sparse) or unexpected:
        raise ValueError("Final dense weights differ from the requested encoder")
    return model


def checked_marker(inputs, name, expected):
    file = marker(inputs,name)
    if digest(file) != expected:
        raise ValueError(f"Wrong mounted {name}")
    return file


def main():
    started = monotonic()
    mounts, output = Path("/kaggle/input"), Path("/kaggle/working")
    source = Path(os.environ["FDX_SOURCE"])
    corpus, variant = os.environ["FDX_CORPUS"], os.environ["FDX_VARIANT"]
    segment = int(os.environ["FDX_SEGMENT"])
    recipe_file = source/"configs/recipes/encoder.toml"
    recipe = tomllib.loads(recipe_file.read_text())
    model_name = f"{corpus}_{variant}"
    seeds = json.loads(checked_marker(mounts,"fdx-encoder-seeds.json",os.environ["FDX_SEEDS_SHA"]).read_text())
    spec = seeds["models"][model_name]
    if (seeds["seed"] != recipe["training"]["seed"] or
            seeds["torch"].split("+")[0] != str(torch.__version__).split("+")[0] or
            digest(Path(train.__file__)) != NATIVE_SHA):
        raise ValueError("Incompatible trainer or seed reference")
    identity = dict(model=model_name,recipe=digest(recipe_file),trainer=NATIVE_SHA,torch=str(torch.__version__))
    temp = max((p for p in (Path("/kaggle/temp"),Path("/tmp")) if p.is_dir()),key=lambda p:shutil.disk_usage(p).free)
    with TemporaryDirectory(dir=temp) as directory:
        scratch = Path(directory)
        device = gpu_device(output,scratch)
        anchor = scratch/"fdx-seed.json"
        write_record(anchor,dict(step=0,identity=identity,seed=seeds["seed"],logical_steps=spec["logical_steps"],
                                 sparse=spec["sparse"],corpus_sha256=os.environ["FDX_CORPUS_SHA"],
                                 auxiliary_sha256=os.environ.get("FDX_AUX_SHA")))
        if segment == 1:
            (output/anchor.name).write_bytes(anchor.read_bytes())
        chain = extend_chain(mounts,anchor,segment)
        tag = "all" if corpus in ("all","no_test") else corpus
        manifest = "fdx-corpus.json" if tag == "all" else f"fdx-{tag}.json"
        folder = corpus_files(marker(mounts,manifest),scratch,os.environ["FDX_CORPUS_SHA"],tag)
        counts, content = None, folder
        if corpus == "no_test":
            proof = checked_marker(mounts,"fdx-no-test-counts.json",os.environ["FDX_AUX_SHA"])
            expected = json.loads(proof.read_text())
            counts = []
            for key in ("item_cnt","item_cnt_fe","item_cnt_new"):
                file = proof.parent/(key+".npy")
                if digest(file) != expected[key]["sha256"]:
                    raise ValueError(f"Wrong no-test count array {key}")
                counts.append(mapped(file))
        elif tag != "all":
            proof = checked_marker(mounts,"fdx-full-content.json",os.environ["FDX_AUX_SHA"])
            expected = json.loads(proof.read_text())
            content = proof.parent
            for key,sha in zip(("rows","index","item_has"),[*expected["sha256"],expected["mask_sha256"]],strict=True):
                if digest(content/(key+".npy")) != sha:
                    raise ValueError(f"Wrong full-content {key} table")
        staging = scratch/"snapshots" if shutil.disk_usage(scratch).free >= (56<<30) else None
        state = ColdSnapshots(output/"optimizer-delta",identity,chain,segment,started+10*3600,
                              int(os.environ["FDX_MAX_STEPS"]),staging=staging,profile=True)
        model = fit_segment(corpus,variant,recipe,device,folder,content,scratch,output,state,counts)
        if model is None:
            return
        progress = json.loads((output/"fdx-progress.json").read_text())
        if progress["step"] != spec["logical_steps"] or state.last_saved != progress["step"]:
            raise ValueError("Final weights did not reach the native schedule")
        write_record(output/"fdx-complete.json",dict(**progress,format="seed+optimizer-deltas",
                     base_sha256=digest(anchor),pointer_sha256=digest(state.current),identity=identity))


if __name__ == "__main__":
    main()
