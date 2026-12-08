"""Capture atomically committed v9 states and average all parameters on CPU."""
import fcntl
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .. import data, full_epochs, learn
from ... import evaluate as ev


ENDS = (1024, 2560, 5120)
WIDTH = 32
RAW = full_epochs.JOB
OUT = learn.ROOT / "v9-adam23-mean32"
PROTOCOL = "native-v9-seed23-last32-sequential-completed-source-shards-v1"
BUFFER_NAMES = {"f_mean", "f_std"}


def interval(index):
    return next((e for e in ENDS if e - WIDTH < index <= e), None)


def capture(folder, index):
    """Runs under the training lock after the native atomic commit; no model copy or GPU work."""
    end = interval(index)
    if end is None or folder != RAW:
        return
    completed = OUT / f"{end}-lineage.json"
    if completed.is_file():
        row = json.loads(completed.read_text())["records"][index - (end - WIDTH + 1)]
        if row["index"] != index:
            raise ValueError("Different index at a completed window")
        check_duplicate(folder / "resume.pt", row)
        return
    link_resume(folder / "resume.pt", OUT / "spool" / str(end) / f"{index}.pt")


def link_resume(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except FileExistsError:
        if not os.path.samefile(source, dest) and ev.sha(source) != ev.sha(dest):
            raise ValueError(f"Conflicting completed shard at {dest}")


def cpu_load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def signature(value):
    return hashlib.sha256((json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False) + "\n").encode()).hexdigest()


def tensors_sha(tensors):
    h = hashlib.sha256()
    for key, value in sorted(tensors.items()):
        array = value.detach().contiguous().numpy()
        h.update(json.dumps([key, array.dtype.str, list(array.shape)], separators=(",", ":")).encode() + b"\0")
        h.update(array.tobytes())
    return h.hexdigest()


@lru_cache(maxsize=1)
def schema():
    with torch.random.fork_rng(devices=[]):
        net = data.source_model()
    if set(dict(net.named_buffers())) != BUFFER_NAMES:
        raise ValueError("Unexpected persistent buffers in the native v9")
    params = dict(net.named_parameters())
    if set(net.state_dict()) != set(params) | BUFFER_NAMES:
        raise ValueError("Unclassified v9 state")
    return {k: (v.shape, v.dtype) for k, v in net.state_dict().items()}


def inspect_model(model):
    fields = schema()
    if set(model) != set(fields):
        raise ValueError("Wrong state keys")
    for key, tensor in model.items():
        if (tensor.device.type != "cpu" or (tensor.shape, tensor.dtype) != fields[key]
                or not tensor.is_floating_point() or not torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid native tensor {key}")


def receipt(state, file_sha):
    index = state["index"]
    record = state["records"][-1]
    if (index != len(state["records"]) or record["index"] != index or state["step"] != record["step"]
            or record["updates"] < 1 or state["recipe"]["seed"] != 23
            or full_epochs.stamp_json(state["recipe"]) != full_epochs.RECIPE_SHA):
        raise ValueError("Different source seed, recipe or committed optimizer step")
    inspect_model(state["model"])
    return dict(index=index, part=record["part"], step=record["step"], updates=record["updates"],
                eligible_sha=record["eligible_sha"], native_keys_sha=record["native_keys_sha"],
                donor_sha=record["donor_sha"], record_sha=signature(record), resume_sha=file_sha,
                model_sha=tensors_sha(state["model"]))


def check_duplicate(path, prior):
    if prior["resume_sha"]:
        if ev.sha(path) != prior["resume_sha"]:
            raise ValueError("Another source commit was recorded at a consumed index")
        return
    current = receipt(cpu_load(path), ev.sha(path))
    if any(current[k] != prior[k] for k in ("index", "step", "model_sha", "record_sha")):
        raise ValueError("Repaired final native checkpoint differs from the resume commit")


def empty(indices):
    return dict(indices=list(indices), records=[], buffers={}, sums={})


def append(acc, state, record):
    """One observation contributes exactly once, in the declared order."""
    prev = acc["records"]
    indices = acc["indices"]
    ordinal = len(prev)
    if ordinal >= len(indices) or indices[ordinal] != record["index"]:
        raise ValueError("Missing, repeated or out-of-order source state")
    if prev and (record["part"] in {v["part"] for v in prev} or record["step"] <= prev[-1]["step"]):
        raise ValueError("Repeated source part or non-increasing update count")
    if prev and record["index"] == prev[-1]["index"] + 1:
        if record["step"] - prev[-1]["step"] != record["updates"]:
            raise ValueError("Two adjacent shards do not account for every optimizer step")
    model = state["model"]
    buffers = {k: model[k] for k in BUFFER_NAMES}
    if prev and tensors_sha(buffers) != tensors_sha(acc["buffers"]):
        raise ValueError("Normalization buffers changed inside the averaging window")
    if not prev:
        acc["buffers"] = {k: t.clone() for k, t in sorted(buffers.items())}
        acc["sums"] = {k: torch.zeros_like(t, dtype=torch.float64) for k, t in sorted(model.items())
                       if k not in BUFFER_NAMES}
    for key, total in acc["sums"].items():
        total.add_(model[key])
    prev.append(record)


def store(path, state):
    # Writing through an open file gives a stable archive name whatever the directory.
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def padvance(partial, indices, spool, require_optimizer, max_index=None, native_tail=None):
    """Drain a prefix. A link is removed only after the matching sum is atomically saved."""
    if partial.is_file():
        acc = cpu_load(partial)
        if (acc["indices"] != list(indices)
                or [r["index"] for r in acc["records"]] != list(indices[:len(acc["records"])])
                or acc.pop("tensor_sha") != tensors_sha({**acc["sums"], **acc["buffers"]})):
            raise ValueError("Damaged partial averaging state")
    else:
        acc = empty(indices)
    for record in acc["records"]:
        path = spool / f"{record['index']}.pt"
        if path.is_file():
            check_duplicate(path, record)
            path.unlink()
    for index in indices[len(acc["records"]):]:
        path = spool / f"{index}.pt"
        if max_index is not None and index > max_index:
            break
        is_link = path.is_file()
        if not is_link:
            if native_tail is None or not native_tail.is_file():
                break
            if index != indices[-1]:
                raise ValueError(f"Missing exact within-window training commit {index} despite a completed milestone")
            # A restart can repair the official last checkpoint from resume after a failure
            # before the final hard link. It contains the exact same committed model + record.
            path = native_tail
        # The native trainer never mutates this inode after its atomic rename.
        state = cpu_load(path)
        if require_optimizer and is_link and "optimizer" not in state:
            raise ValueError("A training commit with resume optimizer state is required")
        obs = receipt(state, ev.sha(path))
        obs["source_kind"] = "resume" if is_link else "repaired_native_milestone"
        obs["source_file_sha"] = obs["resume_sha"]
        if not is_link:
            obs["resume_sha"] = None
        append(acc, state, obs)
        fingerprint = tensors_sha({**acc["sums"], **acc["buffers"]})
        store(partial, {**acc, "tensor_sha": fingerprint})
        if is_link:
            path.unlink()
    return acc


def finish(acc, native, out):
    indices = acc["indices"]
    records = acc["records"]
    end = indices[-1]
    if (len(records) != len(indices) or native["index"] != end
            or [r["index"] for r in records] != indices
            or any(signature(native["records"][r["index"] - 1]) != r["record_sha"] for r in records)
            or tensors_sha(native["model"]) != records[-1]["model_sha"]):
        raise ValueError("Averaged source states are outside the genuine last checkpoint's trajectory")
    fp64 = {k: v / len(records) for k, v in acc["sums"].items()}
    model = {k: (fp64[k].to(v.dtype) if k in fp64 else acc["buffers"][k]) for k, v in native["model"].items()}
    weights = out / f"{end}-weights-f64.pt"
    checkpoint = out / f"{end}.pt"
    before = tensors_sha({**fp64, **acc["buffers"]})
    final = tensors_sha(model)
    if not weights.is_file():
        store(weights, {**fp64, **acc["buffers"]})
    if tensors_sha(cpu_load(weights)) != before:
        raise ValueError("Stored float64 mean differs")
    if not checkpoint.is_file():
        store(checkpoint, {k: (model if k == "model" else v) for k, v in native.items() if k != "optimizer"})
    restored = cpu_load(checkpoint)
    if (tensors_sha(restored["model"]) != final or restored["recipe"] != native["recipe"]
            or restored["records"] != native["records"] or restored["index"] != end or restored["step"] != native["step"]):
        raise ValueError("Published mean does not reproduce the accumulated state")
    return dict(mean_checkpoint_sha=ev.sha(checkpoint), full_precision_sha=ev.sha(weights), mean_model_sha=final,
                f64_tensor_sha=before, buffer_names=sorted(BUFFER_NAMES), buffer_sha=tensors_sha(acc["buffers"]),
                parameter_tensors=len(fp64), parameter_values=sum(t.numel() for t in fp64.values()))


def advance(end):
    """Consume available immutable states on CPU. Return True only after verifying the completed release."""
    if end not in ENDS:
        raise ValueError(end)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{end}-lineage.json"
    native = RAW / f"{end}.pt"
    indices = list(range(end - WIDTH + 1, end + 1))
    spool = OUT / "spool" / str(end)
    partial = OUT / f"{end}-partial.pt"
    with (OUT / f"{end}-collector.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if path.is_file():
            note = json.loads(path.read_text())
            if (note["protocol"] != PROTOCOL or note["recipe_sha"] != full_epochs.RECIPE_SHA
                    or note["end"] != end or note["start"] != indices[0]
                    or [r["index"] for r in note["records"]] != indices
                    or len({r["part"] for r in note["records"]}) != WIDTH
                    or note["last_checkpoint_sha"] != ev.sha(native)
                    or note["mean_checkpoint_sha"] != ev.sha(OUT / f"{end}.pt")
                    or note["full_precision_sha"] != ev.sha(OUT / f"{end}-weights-f64.pt")):
                raise ValueError("Changed SWA checkpoint or contribution manifest")
            for r in note["records"]:
                extra = spool / f"{r['index']}.pt"
                if extra.is_file():
                    check_duplicate(extra, r)
                    extra.unlink()
            partial.unlink(missing_ok=True)
            return True
        acc = padvance(partial, indices, spool, require_optimizer=True, native_tail=native)
        if len(acc["records"]) != WIDTH or not native.is_file():
            return False
        state = cpu_load(native)
        info = finish(acc, state, OUT)
        ev.write_report(path, dict(protocol=PROTOCOL, start=indices[0], end=end, records=acc["records"],
                                   recipe_sha=full_epochs.RECIPE_SHA, last_checkpoint_sha=ev.sha(native), **info))
        partial.unlink(missing_ok=True)
        return True
