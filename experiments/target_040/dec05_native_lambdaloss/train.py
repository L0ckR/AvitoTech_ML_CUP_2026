"""Fit CE and full-slate swap-weighted LambdaLoss on the same registered validation batches."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from avito_ranker.model import Ranker
from avito_ranker.training.loss import listwise_loss

from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_native_ft import run as base
from ..dec05_native_ft.finish import net
from ..dec05_teacher_gate.student import memory_batch
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .loss import CE_WEIGHT, PAIR_SCALE, hybrid, lambda_loss, smoke

OUT = base.HOST / "dec05_native_lambdaloss"
CE = base.ROOT / "student"
CHECKPOINT = "16a2aae5a60a7a746e71a88644dba26deffc7aa479653b92a81ab8b12825dce2"


def plan(c, name, fit):
    seed = (
        base.SEED
        if name == "forward"
        else base.SEED + 1 + int(name.removeprefix("fold"))
    )
    srcn = c["train"]["M"].to_numpy()[c["source"]]
    prefix, tail = base.plans(c["val"].feed_sizes, srcn, c["groups"], fit, seed)
    batches = [*prefix, *(v["val"][1] for v in tail)]
    assert all(v["val"][0] == "val" for v in tail)
    roster = np.concatenate(batches).astype("<i8")
    assert len(roster) == len(fit) + 4400 and np.isin(roster, fit).all()
    prior = CE / name
    if name != "forward":
        prior = prior / "cuda"
    old = json.loads((prior / "protocol.json").read_text())
    for key, value in c["spec"].items():
        assert old[key] == value, f"Archived CE settings differ at {key}"
    assert old["steps"] == len(batches) and old["common_prefix_steps"] == len(prefix)
    assert old["vfit_sha256"] == digest(fit.astype("<i8"))
    assert old["model_sha256"] == CHECKPOINT
    return (
        batches,
        seed,
        prior,
        {
            **old,
            "ordered_flat_fidx_sha256": digest(roster),
            "batch_sizes_sha256": digest(
                np.array(list(map(len, batches)), dtype="<i8")
            ),
        },
    )


def real_gradient(c):
    data = c["val"]
    fit = c["ids"]
    ids = fit[np.argsort(data.feed_sizes[fit])[[0, len(fit) // 2, -2, -1]]]
    model = net(c).eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        b = memory_batch(data.gather(ids), c["dev"])
        pred = model(b).float()
    s = pred.clone().detach().requires_grad_()
    target, mask = b.target.clone(), b.candidate_mask.clone()
    metrics = {}
    grads = {}
    for label, fn in (
        ("ce", listwise_loss),
        ("scaled_lambda", lambda_loss),
        ("hybrid", hybrid),
    ):
        loss = fn(s, target, mask, base.FEEDS)
        grads[label] = torch.autograd.grad(loss, s)[0]
        metrics[label] = {
            "loss": loss.detach().item(),
            "per_slate_gradient_l1": grads[label].abs().sum(1).tolist(),
        }
    torch.testing.assert_close(
        grads["hybrid"],
        CE_WEIGHT * grads["ce"] + (1 - CE_WEIGHT) * grads["scaled_lambda"],
    )
    return {
        "fit_feeds": ids.tolist(),
        "lengths": data.feed_sizes[ids].tolist(),
        "clicked": b.target.sum(1).tolist(),
        "outcomes": metrics,
    }


def train_arm(
    c,
    name,
    kind,
    batches,
    seed,
    original,
    spec,
    *,
    output_root=OUT,
    reuse_common=True,
    objective_parameters=None,
):
    folder = output_root / name / kind
    folder.mkdir(parents=True, exist_ok=True)
    if objective_parameters is None:
        objective_parameters = {"pair_scale": PAIR_SCALE, "ce_mixture": CE_WEIGHT}
    state = {**spec, "objective": kind, **objective_parameters}
    final = folder / "model.pt"
    if final.exists():
        blob = torch.load(final, map_location="cpu", weights_only=True, mmap=True)
        assert blob["protocol"] == state
        return final
    m = Ranker(c["cfg"]).to(c["dev"])
    m.load_state_dict(c["pack"]["model"])
    opt = base.warm(m, seed)
    pending = folder / "progress.pt"
    start = base.restore(pending, m, opt, state) if pending.exists() else 0
    if kind == "ce" and reuse_common and not start:
        # The original fold-2 tree has the identical val-prefix state, including AdamW moments.
        original_meta = json.loads((original / "protocol.json").read_text())
        start = base.restore(original / "common.pt", m, opt, original_meta)
        assert start == original_meta["common_prefix_steps"]
    fn = hybrid if kind == "hybrid" else listwise_loss
    then = time.monotonic()
    for i in range(start, len(batches)):
        loss, norm = base.step(
            m, opt, c["val"], batches[i], i, len(batches), seed, criterion=fn
        )
        if i == start or (i + 1) % 25 == 0 or i + 1 == len(batches):
            assert torch.isfinite(norm).item() and torch.isfinite(loss).item()
            base.copy_state(pending, m, opt, state, i + 1)
            print(
                name,
                kind,
                i + 1,
                "/",
                len(batches),
                "loss",
                round(loss.item(), 5),
                "seconds",
                round(time.monotonic() - then, 1),
                flush=True,
            )
    base.atomic_torch(
        final,
        {
            "state": m.state_dict(),
            "inference_domain": m.inference_domain,
            "protocol": state,
        },
    )
    return final


def run(stage):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    _, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(base.GPU_LIMIT / total)
    torch.cuda.reset_peak_memory_stats()
    OUT.mkdir(exist_ok=True)
    c = base.context("student", dev)
    assert c["spec"]["model_sha256"] == CHECKPOINT
    smoke_path = OUT / "smoke.json"
    if not smoke_path.exists():
        checks = {
            "hand_gradient": smoke(),
            "real_batch": real_gradient(c),
            "checkpoint_sha256": CHECKPOINT,
            "peak_cuda_reserved": torch.cuda.max_memory_reserved(),
        }
        json_out(smoke_path, checks)
        json_out(Path(__file__).with_name("smoke.json"), checks)
        print("smoke", checks["real_batch"], flush=True)
    if stage == "smoke":
        return
    test = None
    if stage in ("all", "temporal"):
        ids = c["ids"]
        b, seed, p, spec = plan(c, "forward", ids)
        path = train_arm(c, "forward", "hybrid", b, seed, p, spec)
        held = np.flatnonzero(c["waves"]["early"] | c["waves"]["late"])
        vf = OUT / "forward/hybrid/val.npy"
        if not vf.exists():
            write_array(vf, base.score(net(c, path), c["val"], held))
        from .evaluate import forward

        forward(c, spec)
        if stage == "temporal":
            return
    assert (OUT / "forward-results.json").is_file()
    for j, (fit, held) in enumerate(c["folds"]):
        name = f"fold{j}"
        ids = fit[c["clean"][fit]]
        users = c["vt"]["user_id"].to_numpy()
        held_users = users[held]
        assert not np.isin(users[ids], held_users[held_users > 0]).any()
        b, seed, p, spec = plan(c, name, ids)
        rows = np.isin(np.arange(c["val"].n_feeds), held).repeat(c["val"].feed_sizes)
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        done = dest / "complete.json"
        if done.exists():
            rec = json.loads(done.read_text())
            for f, sha in rec["files"].items():
                assert blend.sha256(Path(f)) == sha
            continue
        files = {}
        ce_rec = json.loads((p.parent / "complete.json").read_text())
        borrowed = ce_rec["arm"] == "val"
        for kind in ("hybrid", "ce"):
            if kind == "ce" and borrowed:
                v, t = p / "oof-held.npy", p / "test.npy"
                for f in (v, t):
                    assert blend.sha256(f) == ce_rec["files"][f.name]
            else:
                path = train_arm(c, name, kind, b, seed, p, spec)
                m = net(c, path)
                v, t = path.parent / "oof-held.npy", path.parent / "test.npy"
                if not v.exists():
                    write_array(v, base.score(m, c["val"], held)[rows])
                if not t.exists():
                    if test is None:
                        test = base.load_eval("test", c["base"], c["val"].device)
                    write_array(t, base.score(m, test))
                del m
            files[kind] = {"val": str(v), "test": str(t)}
        rec = {
            "source_sha256": CHECKPOINT,
            "reused_ce": borrowed,
            "streams": files,
            "files": {
                f: blend.sha256(Path(f))
                for pair in files.values()
                for f in pair.values()
            },
            "gpu_peak_bytes": torch.cuda.max_memory_reserved(),
            "protocol": spec,
        }
        json_out(done, rec)
        print(name, "complete", "reused CE", borrowed, flush=True)
        gc.collect()
    from .evaluate import complete

    complete(c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("smoke", "temporal", "oof", "all"))
    run(ap.parse_args().stage)
