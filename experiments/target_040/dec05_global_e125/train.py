"""Compare matched global-panel draws with a shared from-scratch E125 training schedule."""

import gc
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split

from ..dec04_native.panel import OUT as NATIVE
from ..dec04_neural.archive_model import MODEL_SHA, ArchiveRanker
from ..dec04_neural.content import RAW
from ..dec05_e125_packed.panel import cap_indices, cropped, digest, json_out
from ..dec05_e125_packed.train import losses, lr, state_hash, store
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array

ROOT = NATIVE.parent / "dec05_global_e125"
PANELS = NATIVE.parent / "dec05_global_panel"
ARMS = ("uniform", "adapted")
SIZE = int(os.getenv("GLOBAL_E125_SIZE", "16384"))
EPOCHS = int(os.getenv("GLOBAL_E125_EPOCHS", "4"))
OUT = ROOT if SIZE == 16384 else ROOT / f"scaled-{SIZE}-e{EPOCHS}"
BATCH = 64
MICRO = 32
SEED = 512590
GPU_LIMIT = int(2.25 * 1024**3)


def select_device():
    if not os.getenv("GLOBAL_E125_CPU") and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        # On WSL CUDA may expose a process-local memory budget. Also check physical GPU memory.
        try:
            utility = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
            physical = subprocess.check_output(
                [
                    utility,
                    "-i",
                    "0",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError) as error:
            print(
                "Cannot verify free physical GPU memory, choosing CPU",
                error,
                flush=True,
            )
            return torch.device("cpu"), None
        free = min(free, int(physical.strip()) * 1024**2)
        if free >= 5 * 1024**3:
            torch.cuda.set_per_process_memory_fraction(GPU_LIMIT / total)
            return torch.device("cuda"), free
        print("GPU free memory below 5 GiB, choosing CPU", free, flush=True)
    return torch.device("cpu"), None


def source_ids():
    meta = read_feeds("train")
    manifest = json.loads(
        (Path(__file__).parent.parent / "dec05_global_panel/panel.json").read_text()
    )
    if SIZE == 16384:
        arm_manifest = manifest["arms"]
        files = {arm: PANELS / f"{arm}-fidx.npy" for arm in ARMS}
        if EPOCHS != 4:
            raise ValueError("The measured 16k release uses four epochs")
    else:
        scaled = json.loads((ROOT / "scaling/scaling.json").read_text())
        arm_manifest = scaled["stages"][str(SIZE)]["arms"]
        files = {arm: ROOT / f"scaling/{arm}-{SIZE}-fidx.npy" for arm in ARMS}
    forbidden = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    forbidden = forbidden[forbidden > 0]
    with np.load(NATIVE / "global-panel.npz") as panel:
        roster = panel["roster"]
        pilot = roster[panel["pilot"]]
        arrays = {}
        for arm in ARMS:
            ids = np.load(files[arm])
            if (
                len(np.unique(ids)) != SIZE
                or len(ids) != SIZE
                or digest(np.sort(ids)) != arm_manifest[arm]["fidx_sha256"]
                or not np.isin(ids, roster[panel[arm]]).all()
            ):
                raise ValueError(f"{arm} draw differs from global panel")
            if np.isin(meta["user_id"].to_numpy()[ids], forbidden).any():
                raise ValueError(f"Known validation or test buyer in {arm}")
            arrays[arm] = np.sort(ids)
    if np.intersect1d(*arrays.values()).size:
        raise ValueError("Arms overlap")
    if (
        digest(roster) != manifest["global_sha256"]
        or digest(pilot) != manifest["policy_fit_sha256"]
    ):
        raise ValueError("Global policy fit or roster differs from the frozen panel")
    joint = np.unique(np.r_[pilot, arrays["uniform"], arrays["adapted"]])
    if len(joint) * 5 >= len(meta) or len(roster) * 5 > len(meta):
        raise ValueError("Source budget")
    report = {
        "global_panel_sha256": digest(roster),
        "global_panel_feeds": len(roster),
        "total_train": len(meta),
        "source_fidx_sha256": {k: digest(x) for k, x in arrays.items()},
        "arm_train_feeds": SIZE,
        "union_labeled_feeds": len(np.union1d(*arrays.values())),
        "policy_fit_feeds": len(pilot),
        "policy_fit_plus_union": len(joint),
        "global_screen_rows": len(meta),
        "training": ("fixed four epochs" if EPOCHS == 4 else f"fixed {EPOCHS} epoch(s)")
        + ", same initialization and batches of length-sorted ordinals, AdamW maximum LR .001, cosine, weight decay .0001; click CE + .30 auxiliary production-position CE",
        "device_policy": "Source/evaluation data on CPU, transfer minibatches, CUDA allocator limit 2.25 GiB, choose GPU only with at least 5 GiB free",
        "archive_model_sha256": MODEL_SHA,
        "seed": SEED,
        "epochs": EPOCHS,
        "optimizer_batch": BATCH,
        "microbatch": MICRO,
    }
    return meta, arrays, report


def move(batch, device):
    for name in (
        "candidate_mask",
        "candidate_unit",
        "history_unit",
        "user_unit",
        "candidate_category",
        "history_category",
        "history_event_type",
        "history_event_source",
        "history_mask",
        "candidate_no_embedding",
        "candidate_numeric",
        "target",
        "position",
    ):
        value = getattr(batch, name)
        if value is not None:
            setattr(batch, name, value.to(device, non_blocking=True))
    return batch


def groups(raw_sizes, epoch):
    order = np.argsort(raw_sizes, kind="stable").reshape(-1, 512)
    rng = np.random.default_rng(SEED + epoch)
    # Shuffle ordinals within length blocks, then shuffle the fixed-size batches.
    by_length = np.stack([a[rng.permutation(len(a))] for a in order]).reshape(-1, BATCH)
    return by_length[rng.permutation(len(by_length))]


def train_epoch(arm, source, model, opt, epoch, step, total, device):
    model.train()
    begin = time.monotonic()
    data = cropped(source, cap_indices(source, epoch))
    accumulation = 0.0
    for group in groups(source.feed_sizes, epoch):
        opt.param_groups[0]["lr"] = lr(step, total)
        opt.zero_grad(set_to_none=True)
        for idx in np.array_split(group, BATCH // MICRO):
            b = move(data.gather(idx, with_positions=True), device)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                loss = losses(model, b).sum() / BATCH
            loss.backward()
            accumulation += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 128 == 0 and not torch.isfinite(norm).item():
            raise ValueError("Nonfinite gradient")
    elapsed = round(time.monotonic() - begin, 3)
    print(
        arm,
        epoch + 1,
        step,
        total,
        elapsed,
        float(accumulation) / (SIZE // BATCH),
        flush=True,
    )
    return step, elapsed, data.n_candidates


def train(arm, source, device, report, free):
    folder = OUT / arm
    done = folder / "fit.json"
    if done.exists():
        if json.loads(done.read_text())["protocol"] != report:
            raise ValueError("Previously trained protocol differs")
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model = ArchiveRanker().to(device)
    initial = state_hash(model)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.0001, fused=device.type == "cuda"
    )
    step = 0
    total = EPOCHS * SIZE // BATCH
    times = []
    counts = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(EPOCHS):
        step, elapsed, candidates = train_epoch(
            arm, source, model, opt, epoch, step, total, device
        )
        times.append(elapsed)
        counts.append(candidates)
    store(folder / f"epoch{EPOCHS}.pt", model.state_dict())
    json_out(
        done,
        {
            "protocol": report,
            "init_sha256": initial,
            "actual_device": str(device),
            "initial_gpu_free_bytes": free,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()
            if device.type == "cuda"
            else 0,
            "epochs_seconds": times,
            "capped_candidate_counts": counts,
            "steps": step,
        },
    )


def eval_data(name):
    cnt = int(read_feeds(name)["M"].sum())
    with patch(
        "avito_ranker.data.loader._inputs_on_device",
        return_value=torch.empty((cnt, 0), dtype=torch.float16),
    ):
        return load_split(name, RAW, "cpu", 256)


def predict(name, device, epoch=EPOCHS, folder=OUT):
    filename = f"{name}.npy" if epoch == EPOCHS else f"epoch{epoch}-{name}.npy"
    if all((folder / arm / filename).exists() for arm in ARMS):
        return
    data = eval_data(name)
    cnt = data.n_candidates
    plans = data.plan_batches(np.arange(data.n_feeds), 3072, 32)
    models = []
    for arm in ARMS:
        model = ArchiveRanker().to(device).eval()
        model.load_state_dict(
            torch.load(
                folder / arm / f"epoch{epoch}.pt", map_location="cpu", weights_only=True
            )
        )
        models.append(model)
    outputs = [np.full(cnt, np.nan, "f4") for _ in ARMS]
    with torch.inference_mode():
        for g in plans:
            batch = data.gather(g)
            idx = batch.candidate_row[batch.candidate_mask].numpy()
            b = move(batch, device)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                for model, out in zip(models, outputs, strict=True):
                    out[idx] = model(b)[b.candidate_mask].float().cpu().numpy()
    for a, out in zip(ARMS, outputs, strict=True):
        if not np.isfinite(out).all():
            raise ValueError(f"Unfilled {name} rows")
        write_array(folder / a / filename, out)
    print("Predicted", name, cnt, epoch, flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    table, ids, report = source_ids()
    json_out(OUT / "protocol.json", report)
    for a in ARMS:
        if (OUT / a / "fit.json").exists():
            continue
        raw = compact_subset(
            table, ids[a], RAW, torch.device("cpu"), 256, scattered=True
        )
        dev, free = select_device()
        print("Training", a, dev, "free bytes", free, flush=True)
        try:
            train(a, raw, dev, report, free)
        except torch.cuda.OutOfMemoryError:
            print("CUDA capped, restarting arm on CPU", a, flush=True)
        if not (OUT / a / "fit.json").exists():
            gc.collect()
            torch.cuda.empty_cache()
            train(a, raw, torch.device("cpu"), report, None)
        del raw
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    fits = [json.loads((OUT / a / "fit.json").read_text()) for a in ARMS]
    if fits[0]["init_sha256"] != fits[1]["init_sha256"] or any(
        x["protocol"] != report for x in fits
    ):
        raise ValueError("Arms used different protocols")
    for name in ("val", "test"):
        dev, _ = select_device()
        try:
            predict(name, dev)
        except torch.cuda.OutOfMemoryError:
            pass
        if any(not (OUT / a / f"{name}.npy").exists() for a in ARMS):
            gc.collect()
            torch.cuda.empty_cache()
            predict(name, torch.device("cpu"))


if __name__ == "__main__":
    main()
