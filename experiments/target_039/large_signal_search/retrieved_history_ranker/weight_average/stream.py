"""Accumulate the last 32 shard endpoints per seed without archiving 32 full models."""
import argparse
import fcntl
import hashlib
import json
import time

import torch

from . import collect
from .. import evaluate as ev
from ..collab_input import continue_graph as graph


ENDS = (384, 512, 1024, 2048, 3072, 4096, 5120)
WIDTH = 32


def bundle(seed, end):
    return collect.WORK / f"window-{seed}-{end}.pt"


def read(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        state = torch.load(handle, map_location="cpu", weights_only=True)
    return state, digest


def accumulate(acc, state, digest, seed, end, model, plan):
    index = state["index"]
    record = state["last"] if "last" in state else state["records"][-1]
    recipe = state["recipe"]
    expected = end - WIDTH + 1 if acc is None else acc["index"] + 1
    if (index != expected or index > end or record["index"] != index or
            int(plan[index - 1]) != record["part"] or state["steps"] != record["steps"] or
            recipe["seed"] != seed or recipe["model_config"] != model.config.to_dict()):
        raise ValueError(f"Incorrect checkpoint for seed {seed}, expected index {expected}")
    tensors = state["model"]
    model.load_state_dict(tensors, strict=True)
    named = dict(model.named_parameters())
    if acc is None:
        acc = dict(recipe=recipe, sources=[], sums={}, buffers={})
        for key, tensor in tensors.items():
            if key in named:
                acc["sums"][key] = tensor.double()
            else:
                acc["buffers"][key] = tensor
    else:
        if acc["recipe"] != recipe or state["steps"] <= acc["steps"]:
            raise ValueError("Training trajectory changed")
        for key, total in acc["sums"].items():
            total.add_(tensors[key])
        for key, value in acc["buffers"].items():
            if not torch.equal(value, tensors[key]):
                raise ValueError(f"Model buffer {key} changed")
    acc["index"], acc["steps"] = index, state["steps"]
    acc["sources"].append(digest)
    if index == end:
        if len(acc["sources"]) != WIDTH:
            raise ValueError("Incomplete checkpoint window")
        means = {key: (total / WIDTH).to(tensors[key].dtype) for key, total in acc.pop("sums").items()}
        acc["mean"] = {**acc.pop("buffers"), **means}
        acc["last"] = tensors
    return acc


def collect_live():
    bases = {seed: graph.load_source_graph(seed, 128, "cpu")[0] for seed in collect.SEEDS}
    plan = graph.schedule()
    for end in ENDS:
        paths = {seed: bundle(seed, end) for seed in collect.SEEDS}
        partial = {seed: torch.load(p, map_location="cpu", weights_only=True) if p.exists() else None
                   for seed, p in paths.items()}
        while True:
            complete = 0
            sleep_for = 30
            for seed, acc in partial.items():
                if acc is not None and acc["index"] == end:
                    complete += 1
                    continue
                target = acc["index"] + 1 if acc else end - WIDTH + 1
                job = graph.job_for(seed)
                current = json.loads((job / "progress.json").read_text())["index"]
                if target - current < 10:
                    sleep_for = 1
                if current < target:
                    continue
                state, digest = read(job / "resume.pt")
                partial[seed] = accumulate(acc, state, digest, seed, end, bases[seed], plan)
                graph.save(paths[seed], partial[seed])
                if target in (end - WIDTH + 1, end):
                    print(f"Captured seed {seed}, checkpoint {target}, window ending {end}", flush=True)
            if complete == len(paths):
                break
            time.sleep(sleep_for)


def replay(end):
    from . import forecast

    result = {}
    for seed in collect.SEEDS:
        base, _ = graph.load_source_graph(seed, 128, "cpu")
        old_last, old_mean, sources = forecast.parameters(seed, end)
        acc = None
        plan = graph.schedule()
        for index in range(end - WIDTH + 1, end + 1):
            state, digest = read(collect.frame(seed, index))
            acc = accumulate(acc, state, digest, seed, end, base, plan)
        if acc["sources"] != sources:
            raise ValueError("Frame source digests differ")
        for key, original in (("mean", old_mean), ("last", old_last)):
            for name, tensor in original.state_dict().items():
                if not torch.equal(acc[key][name], tensor):
                    raise ValueError(f"{key}, seed {seed}, parameter {name} differs")
        result[str(seed)] = dict(checkpoints=len(sources), tensors=len(acc["mean"]), identical=True)
    ev.write_report(collect.HERE / f"stream-parity-{end}.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=int, choices=(200, 256))
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.replay:
        replay(args.replay)
    else:
        with (collect.WORK / "stream.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            collect_live()
