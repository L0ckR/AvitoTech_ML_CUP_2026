"""Local GPU controls, paired deployment-length fits and a separate higher-fidelity inner diagnostic."""

import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .run import (
    ANCHOR,
    CONTROL,
    FULL,
    HERE,
    WORK,
    init_model,
    official,
    prepare_batch,
    protocol_parameters,
    schedule,
    setup,
    standalone,
    write,
)
from neural_model import ranking_loss

GW = WORK / "gpu"
MICRO = 16
B = 64


def shuffled_epoch(z, ids, seed, epoch):
    data = z["data"]
    size = np.diff(data.offsets) + np.diff(data.history_offsets)
    rng = np.random.default_rng(seed + 1000003 * epoch)
    perm = rng.permutation(ids)
    chunks = []
    for i in range(0, len(perm), 512):
        x = perm[i : i + 512]
        x = x[np.argsort(size[x], kind="stable")]
        chunks.extend(x[j : j + B] for j in range(0, len(x), B))
    return [chunks[j] for j in rng.permutation(len(chunks))]


def cpu_state(d):
    return {k: v.detach().cpu() for k, v in d.items()}


@torch.inference_mode()
def gpu_predict(z, model, ids):
    model.eval()
    d = z["data"]
    sz = np.diff(d.offsets)
    hi = np.diff(d.history_offsets)
    pool = ids[np.lexsort((sz[ids], hi[ids] // 32, sz[ids] // 32))]
    out = np.full(len(d.keys), np.nan, "f4")
    for j in range(0, len(pool), 32):
        ix = pool[j : j + 32]
        b, _ = prepare_batch(z, ix, False)
        cb = {k: v.to("cuda") for k, v in b.items()}
        pred = model(cb)[~cb["candidate_padding"]].float().cpu().numpy()
        rr = np.concatenate([np.arange(d.offsets[i], d.offsets[i + 1]) for i in ix])
        out[rr] = pred
    return out[z["src"]]


def prior_for(z, seed, path, needs_kl):
    if seed == 666 or not needs_kl:
        return z["teacher"]
    c = GW / "teacher42.npy"
    if c.exists():
        return np.load(c)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model, _ = init_model(state, CONTROL)
    s = gpu_predict(z, model.cuda(), z["final_train"])
    out = np.empty_like(s)
    out[z["src"]] = s
    np.save(c, out)
    return out


def execute(
    z, config, seed, step_groups, name, stage_start, stage_end, use_cosine=True
):
    state_path = ANCHOR.parent.parent / f"seed-{seed}/pretrained.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    teacher = prior_for(z, seed, state_path, config["alpha"] > 0)
    model, opt = init_model(state, config)
    model.cuda()
    # Recreate optimizer once parameters are resident on the target device.
    head = [p for k, p in model.named_parameters() if k.startswith("head.")]
    body = [p for k, p in model.named_parameters() if not k.startswith("head.")]
    opt = torch.optim.AdamW(
        [
            dict(params=head, lr=config["head_lr"]),
            dict(params=body, lr=config["head_lr"] * config["body_ratio"]),
        ],
        weight_decay=0.01,
    )
    path = GW / (name + ".pt")
    if stage_start:
        saved = torch.load(path, map_location="cuda", weights_only=True)
        assert saved["stage"] == stage_start and saved["config"] == config
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
    start = time.monotonic()
    used = []
    model.train()
    tg = dict(z, teacher=teacher)
    for epoch in range(stage_start, stage_end):
        visits = []
        factor = (
            0.1 + 0.9 * (1 + math.cos(math.pi * epoch / 20)) * 0.5
            if use_cosine
            else 1.0
        )
        for pg, mult in zip(opt.param_groups, [1.0, config["body_ratio"]]):
            pg["lr"] = config["head_lr"] * factor * mult
        for step, ix in enumerate(step_groups[epoch]):
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(ix), MICRO):
                torch.manual_seed(
                    seed * 10000000 + epoch * 100000 + step * 4 + j // MICRO
                )
                indices = ix[j : j + MICRO]
                b, t = prepare_batch(tg, indices, config["alpha"] > 0.0)
                b = {k: v.to("cuda") for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s = model(b)
                    hard = ranking_loss(
                        s, b["target"], b["candidate_padding"], kind="listnet"
                    )
                loss = hard
                if config["alpha"]:
                    mask = b["candidate_padding"]
                    lt = F.log_softmax(t.cuda().masked_fill(mask, -1e9), dim=1)
                    ls = F.log_softmax(s.float().masked_fill(mask, -1e9), dim=1)
                    kl = (lt.exp() * (lt - ls)).sum(dim=1).mean()
                    loss = (1 - config["alpha"]) * hard + config["alpha"] * kl
                (loss * (len(indices) / len(ix))).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            visits.extend(ix.tolist())
            if step % 40 == 39:
                print(
                    name, epoch, step + 1, round(time.monotonic() - start), flush=True
                )
        ids = z["data"].feeds["feed_id"].to_numpy()[visits]
        used.append(
            dict(
                visits=len(visits),
                unique=len(np.unique(ids)),
                steps=len(step_groups[epoch]),
                epoch=epoch,
                order_sha256=hashlib.sha256(
                    np.asarray(ids, "<i8").tobytes()
                ).hexdigest(),
            )
        )
    weights = cpu_state(model.state_dict())
    changed = [
        k for k, v in weights.items() if not torch.equal(v, state["state_dict"][k])
    ]
    assert len(changed) == len(weights)
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(stage=stage_end, model=weights, optimizer=opt.state_dict(), config=config),
        tmp,
    )
    tmp.replace(path)
    return model, dict(
        occur=used,
        changed_parameters=sum(p.numel() for p in model.parameters()),
        changed_tensors=len(changed),
        computation_seconds=time.monotonic() - start,
        device=torch.cuda.get_device_name(0),
        gpu_peak_bytes=torch.cuda.max_memory_allocated(),
    )


def control(z):
    p = schedule(z["data"], z["final_train"], FULL).reshape(-1, 64)
    groups = [p[:118], p[118:]]
    row = GW / "schedule66-236.json"
    predicted = WORK / "pred-archive-schedule.npy"
    if row.exists() and predicted.exists():
        audit = json.loads(row.read_text())
        s = np.load(predicted)
    else:
        model, audit = execute(z, CONTROL, 666, groups, "schedule666-236", 0, 2)
        s = gpu_predict(z, model, z["final_hold"])
        np.save(predicted, s)
        write(row, audit)
    assert sum(x["visits"] for x in audit["occur"]) == 15104
    out = official(z, dict(control=s, archive_schedule=s))
    write(HERE / "gpu-archive-schedule.json", dict(audit=audit, waves=out))
    print("archive_schedule", out, flush=True)


def cpu_selected_pair(z):
    cpu = json.loads((HERE / "search.json").read_text())
    assert cpu["selected"] == 0 and cpu["finalist"] == 1
    allp = {}
    audits = {}
    # Use the same 472 length-bucketed batches of 32 as the concurrent FP32 CPU pair.
    plan = schedule(z["data"], z["final_train"], FULL)
    for num, tag in [(0, "control"), (cpu["finalist"], "challenger")]:
        receipt = GW / f"fixedcpu-{num}.json"
        dest = GW / f"fixedcpu-{num}.npy"
        if receipt.exists() and dest.exists():
            audits[tag] = json.loads(receipt.read_text())
            allp[tag] = np.load(dest)
        else:
            model, audit = execute(
                z,
                cpu["parameters"][num],
                666,
                [plan],
                f"fixedcpu-{num}",
                0,
                1,
                use_cosine=False,
            )
            scores = gpu_predict(z, model, z["final_hold"])
            np.save(dest, scores)
            write(receipt, audit)
            allp[tag] = scores
            audits[tag] = audit
    result = official(z, allp)
    write(
        HERE / "gpu-original-selection.json",
        dict(
            choices={"selected": 0, "challenger": cpu["finalist"]},
            audits=audits,
            waves=result,
        ),
    )
    print("fixedgpu", result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["control", "primary"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    GW.mkdir(parents=True, exist_ok=True)
    z = setup()
    print("GPU", torch.cuda.get_device_name(0), torch.cuda.mem_get_info(), flush=True)
    control(z)
    if args.mode == "primary":
        cpu_selected_pair(z)


if __name__ == "__main__":
    main()
