"""Full-network random-domain adaptation with paired, length-matched source slates."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split, plan_batches
from avito_ranker.model import Ranker
from avito_ranker.model.blocks import tf32_matmul
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.training.finetune import check_folds, user_folds
from avito_ranker.training.loss import listwise_loss
from avito_ranker.training.predict import predict

from ..dec04_bounded_features.covis_inputs import attach, expanded
from ..dec04_ensemble.mixer import HOST
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.large_subset import compact_subset

ROOT = HOST / "dec05_native_ft"
NATIVE = HOST / "dec04_native"
SOURCES = {
    "uniform": NATIVE / "panel-density160/covis/exam-uniform",
    "student": NATIVE / "distilled/exam-student",
}
ARMS = ("val", "random", "ordered")
CAP = 8192
FEEDS = 64
SEED = 12295
GPU_LIMIT = int(1.7 * 1024**3)
GPU_MICRO = 4
GPU_EVAL_CANDIDATES = 2048
GPU_EVAL_FEEDS = 16


def atomic_torch(file, obj):
    p = file.with_suffix(".pending")
    torch.save(obj, p)
    p.replace(file)


def arrays():
    train = read_feeds("train")
    val = read_feeds("val")
    test = read_feeds("test")
    paths = HOST / "dec05_source_val_mix"
    groups = {k: np.load(paths / f"{k}-fidx.npy") for k in ("random", "ordered")}
    source = np.sort(np.r_[groups["random"], groups["ordered"]])
    assert len(np.unique(source)) == len(source) == 8800
    forbidden = np.unique(np.r_[test["user_id"].to_numpy(), val["user_id"].to_numpy()])
    forbidden = forbidden[forbidden > 0]
    assert not np.isin(train["user_id"].to_numpy()[source], forbidden).any()
    with np.load(NATIVE / "panel-density160.npz") as panel:
        assert np.isin(source, panel["roster"]).all()
    return (
        train,
        val,
        test,
        source,
        {k: np.searchsorted(source, v) for k, v in groups.items()},
    )


def plans(vn, srcn, groups, vfit, seed):
    rng = np.random.default_rng(seed)
    vid = plan_batches(vn, vfit, CAP, FEEDS, shuffle=True, rng=rng)
    bins = srcn // 10
    extra = []
    for bucket in np.unique(bins[groups["random"]]):
        rr = groups["random"][bins[groups["random"]] == bucket]
        oo = groups["ordered"][bins[groups["ordered"]] == bucket]
        assert len(rr) == len(oo)
        rr = rng.permutation(rr)
        oo = rng.permutation(oo)
        allowed = vfit[vn[vfit] // 10 == bucket]
        if not len(allowed):
            allowed = vfit[
                np.abs(vn[vfit] // 10 - bucket)
                == np.min(np.abs(vn[vfit] // 10 - bucket))
            ]
        vv = rng.choice(allowed, len(rr), replace=len(allowed) < len(rr))
        maxsize = max(vn[vv].max(), srcn[rr].max(), srcn[oo].max())
        stride = int(min(FEEDS, CAP // (16 * ((maxsize + 15) // 16))))
        for i in range(0, len(rr), stride):
            extra.append(
                {
                    "val": ("val", vv[i : i + stride]),
                    "random": ("source", rr[i : i + stride]),
                    "ordered": ("source", oo[i : i + stride]),
                }
            )
    # The prefix is bit-identical for all arms and computed once. Remaining updates are randomly interleaved.
    prefix = vid[: len(vid) // 3]
    tail = [{k: ("val", b) for k in ARMS} for b in vid[len(prefix) :]] + extra
    tail = [tail[i] for i in rng.permutation(len(tail))]
    for arm in ARMS:
        total = sum(len(v) for v in prefix) + sum(len(q[arm][1]) for q in tail)
        assert total == len(vfit) + 4400 and sum(len(q[arm][1]) for q in extra) == 4400
    return prefix, tail


def warm(model, seed):
    torch.manual_seed(seed)
    model.use_validation_domain()
    model.train()
    return torch.optim.AdamW(
        model.parameters(), lr=5e-5, weight_decay=0.02, foreach=True
    )


def step(model, opt, data, idx, n, total, seed, criterion=listwise_loss):
    torch.manual_seed(seed + 100000 + n)
    for p in opt.param_groups:
        p["lr"] = (
            5e-5
            * min(1.0, (n + 1) / 20)
            * (0.1 + 0.9 * (1 + math.cos(math.pi * n / total)) / 2)
        )
    dev = next(model.parameters()).device
    staged = data.device != dev
    if staged:
        from ..dec05_teacher_gate.student import memory_batch
    micro = GPU_MICRO if staged else len(idx)
    opt.zero_grad(set_to_none=True)
    loss = torch.zeros((), device=dev)
    for offset in range(0, len(idx), micro):
        b = data.gather(idx[offset : offset + micro])
        if staged:
            b = memory_batch(b, dev)
        dense = model.dense_features(b)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            s = model(b, dense)
        partial = criterion(s, b.target, b.candidate_mask, FEEDS)
        partial.backward()
        loss += partial.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss, norm


def load_eval(split, base, dev):
    d = load_split(split, base, dev, 256)
    attach(split, d, base)
    assert d.domain_mix is None
    return d


def score(model, data, ids=None):
    dev = next(model.parameters()).device
    if data.device == dev:
        return predict(model, data, ids, max_candidates=CAP, max_feeds=FEEDS)
    from ..dec05_teacher_gate.student import memory_batch

    ids = np.arange(data.n_feeds) if ids is None else ids
    result = np.zeros(data.n_candidates, "f4")
    training = model.training
    model.eval()
    count = 0
    with (
        torch.inference_mode(),
        tf32_matmul(True),
        torch.autocast(dev.type, dtype=torch.bfloat16),
    ):
        for feeds in data.plan_batches(ids, GPU_EVAL_CANDIDATES, GPU_EVAL_FEEDS):
            b = memory_batch(data.gather(feeds), dev)
            mask = b.candidate_mask
            rows = b.candidate_row[mask].cpu().numpy()
            result[rows] = model(b)[mask].float().cpu().numpy()
            count += len(rows)
    assert count == data.feed_sizes[ids].sum() and np.isfinite(result).all()
    model.train(training)
    return result


def copy_state(file, model, opt, state, n):
    atomic_torch(
        file,
        {
            "protocol": state,
            "step": n,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
        },
    )


def restore(file, model, opt, state):
    blob = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
    assert state == blob["protocol"]
    model.load_state_dict(blob["model"])
    opt.load_state_dict(blob["optimizer"])
    return blob["step"]


def context(tag, dev):
    train, val, test, source, groups = arrays()
    out = ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    folder = SOURCES[tag]
    cp = folder / "early.pt"
    pack = torch.load(cp, map_location="cpu", weights_only=True, mmap=True)
    cfg = RankerConfig.from_dict(pack["config"])
    base = InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    assert (
        len(base.columns) == 20
        and expanded(base) == cfg.view
        and cfg.n_finetune_extras == 0
    )
    data = load_eval("val", base, torch.device("cpu"))
    _, ids, waves = temporal_split()
    assert len(ids) == 7492
    folds = user_folds(val["user_id"].to_numpy(), 5)
    check_folds(val["user_id"].to_numpy(), folds)
    test_users = test["user_id"].to_numpy()
    clean = ~np.isin(val["user_id"].to_numpy(), test_users[test_users > 0])
    archived_val = folder / "early-val.npy"
    if tag == "student":
        from .source import choose

        users = val["user_id"].to_numpy()
        eligible = (
            waves["early"] & clean & ~np.isin(users, users[waves["late"] & (users > 0)])
        )
        cp, archived_val, pack["model"], chosen = choose(
            folder, out, cfg, data, dev, eligible, folds, score
        )
    spec = {
        "model_sha256": blend.sha256(cp),
        "source_fidx": {
            k: hashlib.sha256(source[r].astype("<i8").tobytes()).hexdigest()
            for k, r in groups.items()
        },
        "columns": 28,
        "history": 256,
        "lr": 5e-5,
        "wd": 0.02,
        "seed": SEED,
        "trainable": "all FDX parameters supervised by click head",
        "train_domain": "copy random domain to validation row, use that row on every input",
        "loss": "sum per-slate listwise click CE / 64",
        "batch_padded_candidates": CAP,
        "batch_feeds": FEEDS,
        "source_overlap_eval_known_buyers": 0,
    }
    if dev.type == "cuda":
        spec["gpu_execution"] = {
            "allocator_limit": GPU_LIMIT,
            "storage": "CPU with complete dataclass batches transferred to CUDA",
            "training_micro_feeds": GPU_MICRO,
            "eval_max_feeds": GPU_EVAL_FEEDS,
            "eval_max_candidates": GPU_EVAL_CANDIDATES,
            "loss_accumulation": "sum all per-feed CE / 64 before one optimizer update",
            "dropout": "logical step seed shared by all arms; each CUDA microbatch draws its own masks",
        }
    if tag == "student":
        spec["source_checkpoint"] = str(cp)
        spec["source_selection"] = chosen
    return {
        "tag": tag,
        "dev": dev,
        "folder": folder,
        "archived_val": archived_val,
        "out": out,
        "pack": pack,
        "cfg": cfg,
        "base": base,
        "train": train,
        "vt": val,
        "test": test,
        "source": source,
        "groups": groups,
        "val": data,
        "ids": ids,
        "waves": waves,
        "folds": folds,
        "clean": clean,
        "spec": spec,
        "source_data": None,
    }


def fit_split(c, label, fit_ids, arms, only_prefix=False):
    disk = c["out"] / label
    if label != "forward":
        disk = disk / c["dev"].type
    disk.mkdir(exist_ok=True, parents=True)
    seed = SEED + (0 if label == "forward" else int(label.removeprefix("fold")) + 1)
    srcn = c["train"]["M"].to_numpy()[c["source"]]
    p, t = plans(c["val"].feed_sizes, srcn, c["groups"], fit_ids, seed)
    total = len(p) + len(t)
    st = dict(
        **c["spec"],
        split=label,
        train_val_feeds=len(fit_ids),
        vfit_sha256=hashlib.sha256(fit_ids.astype("<i8").tobytes()).hexdigest(),
        steps=total,
        common_prefix_steps=len(p),
        val_slots_each=len(fit_ids) + 4400,
        additional_slots=4400,
        device=c["dev"].type,
    )
    (disk / "protocol.json").write_text(json.dumps(st, indent=2) + "\n")
    model = Ranker(c["cfg"]).to(c["dev"])
    model.load_state_dict(c["pack"]["model"])
    opt = warm(model, seed)
    prefix = disk / "common.pt"
    first = restore(prefix, model, opt, st) if prefix.exists() else 0
    tm = time.monotonic()
    for j in range(first, len(p)):
        loss, norm = step(model, opt, c["val"], p[j], j, total, seed)
        if j == first or (j + 1) % 10 == 0 or j + 1 == len(p):
            assert torch.isfinite(norm).item()
            copy_state(prefix, model, opt, st, j + 1)
            print(
                label,
                "shared",
                j + 1,
                "/",
                len(p),
                "steps_total",
                total,
                "loss",
                loss.item(),
                "seconds",
                round(time.monotonic() - tm, 2),
                flush=True,
            )
    if only_prefix:
        return
    if (
        any(arm != "val" and not (disk / f"{arm}.pt").exists() for arm in arms)
        and c["source_data"] is None
    ):
        dat = compact_subset(
            c["train"], c["source"], c["base"], c["val"].device, 256, scattered=True
        )
        attach("train", dat, c["base"], c["source"])
        assert dat.domain_mix is None
        c["source_data"] = dat
    for arm in arms:
        final = disk / f"{arm}.pt"
        partial = disk / f"{arm}-progress.pt"
        if final.exists():
            continue
        j0 = restore(partial if partial.exists() else prefix, model, opt, st)
        tm = time.monotonic()
        for j in range(j0, total):
            src, idx = t[j - len(p)][arm]
            dat = c["val"] if src == "val" else c["source_data"]
            loss, norm = step(model, opt, dat, idx, j, total, seed)
            if j == j0 or (j + 1) % 25 == 0 or j + 1 == total:
                assert torch.isfinite(norm).item()
                copy_state(partial, model, opt, st, j + 1)
                print(
                    label,
                    arm,
                    j + 1,
                    "/",
                    total,
                    "loss",
                    round(loss.item(), 5),
                    "seconds",
                    round(time.monotonic() - tm, 2),
                    flush=True,
                )
        atomic_torch(
            final,
            {
                "protocol": st,
                "arm": arm,
                "state": model.state_dict(),
                "inference_domain": model.inference_domain,
            },
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=SOURCES)
    ap.add_argument("stage", choices=("prefix", "temporal", "oof", "all"))
    ap.add_argument("device", choices=("cpu", "cuda"))
    a = ap.parse_args()
    torch.set_num_threads(1 if a.device == "cuda" else 2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    result = ROOT / a.model / "results.json"
    if a.stage in ("all", "oof") and result.is_file():
        completed = json.loads(result.read_text())
        assert completed["protocol"]["model_sha256"] == blend.sha256(
            Path(
                completed["protocol"].get(
                    "source_checkpoint", SOURCES[a.model] / "early.pt"
                )
            )
        )
        assert all(
            blend.sha256(Path(file["file"])) == file["sha256"]
            for file in completed["files"].values()
        )
        print("verified completed run", a.model, flush=True)
        return
    if a.device == "cuda":
        _, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(GPU_LIMIT / total)
        torch.cuda.reset_peak_memory_stats()
    c = context(a.model, torch.device(a.device))
    if a.device == "cuda" and not (c["out"] / "gpu-staging-check.json").exists():
        from .source import verify_staging

        verify_staging(c, score, FEEDS)
    print("loaded", a.model, c["spec"], flush=True)
    if a.stage in ("prefix", "all", "temporal"):
        fit_split(c, "forward", c["ids"], ARMS, only_prefix=a.stage == "prefix")
        if a.stage == "prefix":
            return
    from .finish import finish

    finish(c, a.stage)


if __name__ == "__main__":
    main()
