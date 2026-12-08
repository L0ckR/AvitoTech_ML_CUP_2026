"""Continue three complete rankers from identical live optimizer states using hard or distilled targets."""
import argparse
import copy
import fcntl
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch

from ... import evaluate as ev, train
from ...collab_input import continue_graph as graph, pair
from ...collab_input.adapter import CollabInput
from ...domain import exploration
from ...gpu_queue import lease
from ...grouped_adaptation import upstream
from ...weight_average import collect, forecast


HERE = Path(__file__).resolve().parent
WORK = train.WORK / "full-student-512"
START, END = 512, 528
ARMS = ("click", "distill", "shuffled")
ISSUED = "cba3ea669166abdb8fd8b4c226e96dd83cfe4ebbbb791c9058bc023f31a570f8"


def target_function():
    path = upstream.prepare() / "avito_ranker/training/loss.py"
    spec = importlib.util.spec_from_file_location("pinned_avito_loss", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.distillation_target


def startup(device):
    record = json.loads((collect.HERE / "progress-512.json").read_text())
    release = record["release"]
    if (record["selected"], release["sha256"], ev.sha(Path(release["path"]))) != ("mean", ISSUED, ISSUED):
        raise ValueError("Unexpected source release")
    sources = json.loads(forecast.forecast_path("val", 512).with_suffix(".json").read_text())["config"]["sources"]
    teachers = []
    for seed in (42, 666):
        _, model, origins = forecast.parameters(seed, START)
        if origins != sources[str(seed)]:
            raise ValueError("Teacher weights differ from the issued SWA sources")
        teachers.append(model.to(device).eval())
    anchor = train.WORK / "graph-epoch-states/start-42-512.pt"
    proof = json.loads((pair.HERE / "full-state-512.json").read_text())["members"]["42"]
    if ev.sha(anchor) != proof["sha256"] or proof["steps"] != 24791:
        raise ValueError("Incomplete warm start of the production epoch")
    return teachers, anchor, dict(anchor_sha=proof["sha256"], teacher_sources=sources, seed=42,
                                 issued_sha=ISSUED, start=START, end=END, device=device,
                                 schedule=graph.schedule()[START:END].tolist(),
                                 protocol_sha=ev.sha(HERE / "protocol.md"))


@torch.inference_mode()
def target_columns(shard, covis, lut, ids, policy, teachers, distill):
    # Read only eligible complete slates. A negative sentinel reveals accidental access to excluded rows.
    n = len(shard.iid)
    device = lut.device
    outputs = {name: torch.full((n,), -1., device=device) for name in ARMS[1:]}
    root_rng = np.random.default_rng(81242 + shard.part)
    permutation = np.arange(n, dtype="i8")
    for j in ids:
        lo, hi = shard.offset[j:j+2]
        permutation[lo:hi] = lo + root_rng.permutation(hi - lo)
    permutation = torch.as_tensor(permutation, device=device)
    logits = torch.full((n,), torch.nan, device=device)
    for batch_ids in train.batches(shard, ids, 64, np.random.default_rng(99), False):
        b = covis.convert(batch_ids, lut, policy)
        mask = b.candidate_mask
        with torch.autocast(device.type, dtype=torch.bfloat16):
            dense = teachers[0].dense_features(b)
            score = (teachers[0](b, dense).float() + teachers[1](b, dense).float()) * .5
        score -= (score.masked_fill(~mask, 0.).sum(1) / mask.sum(1))[:, None]
        rows = b.candidate_row[mask]
        logits[rows] = score[mask]
        sampled = logits[permutation[b.candidate_row]]
        if not torch.equal(sampled.masked_fill(~mask, -1e4).sort(1).values,
                           score.masked_fill(~mask, -1e4).sort(1).values):
            raise ValueError("The negative control changed the per-slate teacher distribution")
        for name, raw in (("distill", score), ("shuffled", sampled)):
            target = distill(b.target, raw, mask, .5)
            target_mass = (b.target.sum(1) > 0).float()
            if not torch.allclose(target.sum(1), target_mass, rtol=1e-5, atol=1e-6):
                raise ValueError("Invalid soft target or cross-slate permutation")
            outputs[name][rows] = target[mask]
    return outputs


def block_with_targets(block, target):
    view = copy.copy(block)
    view.tensors = {**block.tensors, "target": target}
    return view


def prepare_arms(root, anchor, device, proof):
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "recipe.json"
    if marker.exists() and json.loads(marker.read_text()) != proof:
        raise ValueError("Changed full-student recipe")
    if not marker.exists():
        ev.write_report(marker, proof)
    members = {}
    for name in ARMS:
        folder = root / name
        folder.mkdir(exist_ok=True)
        if not (folder / "resume.pt").exists():
            os.link(anchor, folder / "resume.pt")
        members[name] = graph.GraphRun(42, device, folder)
    return members


def advance(members, teachers, distill, index, bank, device, limit=0):
    part = int(graph.schedule()[index])
    shard, block, lut = train.prepare("train", part, bank, device)
    covis = CollabInput(block)
    policy = exploration(shard)
    ids = np.flatnonzero(~np.isin(shard.uid, pair.excluded_buyers()))
    if limit:
        ids = ids[:limit]
    torch.set_float32_matmul_precision("highest")
    try:
        vectors = target_columns(shard, covis, lut, ids, policy, teachers, distill)
    finally:
        torch.set_float32_matmul_precision("high")
    records = {}
    for name, member in members.items():
        if member.index > index:
            continue
        if member.index != index:
            raise ValueError("Inconsistent student cursor")
        selected = block if name == "click" else block_with_targets(block, vectors[name])
        records[name] = member.learn(shard, selected, lut, covis, policy, ids)
        if not limit:
            member.persist()
    if len({(m.index, m.steps) for m in members.values()}) != 1:
        raise ValueError("Different optimization budgets")
    return records


def run(device, root, smoke):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1 if device == "cpu" else 2)
        torch.set_float32_matmul_precision("high")
        distill = target_function()
        with lease(device):
            teachers, anchor, proof = startup(device)
            if not smoke:
                proof["fit_code_sha"] = ev.sha(Path(__file__))
                proof["source_trainer_sha"] = ev.sha(Path(train.__file__))
            members = prepare_arms(root, anchor, device, {**proof, "smoke": smoke})
            bank = train.get_bank("train", "mmap", device)
            if smoke:
                initial = {k:p.detach().clone() for k,p in members["click"].model.named_parameters() if p.requires_grad}
                result = advance(members, teachers, distill, START, bank, device, 128)
                names = ("click", "distill", "shuffled")
                states = {a: dict(members[a].model.named_parameters()) for a in names}
                changed = {a:sum(not torch.equal(states[a][k],v) for k,v in initial.items()) for a in names}
                distinct = {a:sum(not torch.equal(states["distill"][k],states[a][k]) for k in initial)
                            for a in ("click","shuffled")}
                if min(changed.values()) < 20 or min(distinct.values()) < 20 or any(m.steps!=24792 for m in members.values()):
                    raise ValueError("An arm failed to update the full network")
                ev.write_report(HERE / "cpu-update.json", dict(records=result, changed_parameters=changed,
                                parameters_different_to_distill=distinct, initial_trainable_tensors=len(initial),
                                anchor_sha=proof["anchor_sha"],teacher_submission_sha=ISSUED))
                print(result, changed, distinct, flush=True)
                return
            begin = min(m.index for m in members.values())
            stop = min(END, begin + 4)
            for j in range(begin, stop):
                records = advance(members, teachers, distill, j, bank, device)
                print("KD", j+1, records, flush=True)
            if stop == END:
                ev.write_report(HERE / "trained.json", dict(recipe=ev.sha(root/"recipe.json"), index=END,
                                members={k:ev.sha(m.folder/"resume.pt") for k,m in members.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run("cpu" if args.smoke else "cuda", WORK / ("cpu-smoke" if args.smoke else "production"), args.smoke)
