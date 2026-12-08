"""Interleave matched training arms by epoch and persist AdamW, model and RNG after every epoch."""

import gc
import json

import numpy as np
import torch

from ..dec04_readout import ridge
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_e125_packed.train import state_hash
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import save_progress, write_array
from .train import (
    ARMS,
    BATCH,
    EPOCHS,
    OUT,
    RAW,
    SEED,
    SIZE,
    ArchiveRanker,
    eval_data,
    move,
    predict,
    select_device,
    source_ids,
    train_epoch,
)


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def early_predictions(model, data, clean, device):
    flat = np.full(data.n_candidates, np.nan, "f4")
    model.eval()
    with torch.inference_mode():
        for g in data.plan_batches(np.flatnonzero(clean), 3072, 32):
            batch = data.gather(g)
            rows = batch.candidate_row[batch.candidate_mask].numpy()
            b = move(batch, device)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                flat[rows] = model(b)[b.candidate_mask].float().cpu().numpy()
    vals = flat[np.repeat(clean, data.feed_sizes)]
    if not np.isfinite(vals).all():
        raise ValueError("Missing early scores")
    return vals


def run_epoch(arm, source, ev, clean, epoch, dev, free, protocol):
    path = OUT / arm
    done = path / f"epoch{epoch}.json"
    if done.exists():
        return
    torch.manual_seed(SEED)
    model = ArchiveRanker().to(dev)
    initial = state_hash(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.0001, fused=dev.type == "cuda"
    )
    step = 0
    if epoch > 1:
        prev = torch.load(
            path / f"resume{epoch - 1}.pt", map_location="cpu", weights_only=True
        )
        if (
            prev["protocol"] != protocol
            or prev["epoch"] != epoch - 1
            or prev["initial"] != initial
        ):
            raise ValueError(f"{arm} checkpoint mismatch")
        model.load_state_dict(
            torch.load(
                path / f"epoch{epoch - 1}.pt", map_location="cpu", weights_only=True
            )
        )
        optimizer.load_state_dict(prev["optimizer"])
        for group in optimizer.param_groups:
            group["fused"] = dev.type == "cuda"
        torch.set_rng_state(prev["cpu_rng"])
        if dev.type == "cuda" and prev["cuda_rng"] is not None:
            torch.cuda.set_rng_state(prev["cuda_rng"], dev)
        step = prev["step"]
    if step != (epoch - 1) * SIZE // BATCH:
        raise ValueError("Optimizer step counter")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    step, seconds, candidates = train_epoch(
        arm, source, model, optimizer, epoch - 1, step, EPOCHS * SIZE // BATCH, dev
    )
    save_progress(path / f"epoch{epoch}.pt", model.state_dict())
    save_progress(
        path / f"resume{epoch}.pt",
        {
            "protocol": protocol,
            "epoch": epoch,
            "initial": initial,
            "step": step,
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
        },
    )
    vals = early_predictions(model, ev, clean, dev)
    sizes = ev.feed_sizes[clean]
    ys = ev.targets[np.repeat(clean, ev.feed_sizes)]
    ndcg = float(ridge.score(sizes, ys, vals).mean())
    write_array(path / f"early{epoch}.npy", vals)
    info = {
        "epoch": epoch,
        "init_sha256": initial,
        "step": step,
        "device": str(dev),
        "free_bytes_before": free,
        "seconds": seconds,
        "candidate_exposures": candidates,
        "early_disjoint_ndcg": ndcg,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved()
        if dev.type == "cuda"
        else 0,
    }
    print("Early", arm, epoch, ndcg, flush=True)
    json_out(done, info)


def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    table, ids, protocol = source_ids()
    *_, clean = split_data()
    protocol["early_diagnostic"] = {
        "feeds": int(clean.sum()),
        "fidx_sha256": digest(np.flatnonzero(clean)),
        "purpose": "Monitoring only; predeclared final epoch and raw 50/50 remain fixed.",
    }
    existing = OUT / "protocol.json"
    if existing.exists() and json.loads(existing.read_text()) != protocol:
        raise ValueError("Previously stored protocol differs")
    json_out(existing, protocol)
    ev = eval_data("val")
    lengths = ev.feed_sizes[clean]
    ys = ev.targets[np.repeat(clean, ev.feed_sizes)]
    sources = {}
    for arm in ARMS:
        path = OUT / arm
        path.mkdir(exist_ok=True)
        missing = [
            e for e in range(1, EPOCHS + 1) if not (path / f"epoch{e}.json").exists()
        ]
        if missing:
            sources[arm] = compact_subset(
                table, ids[arm], RAW, torch.device("cpu"), 256, scattered=True
            )
    early_curve = {}
    device_at_admission = None
    for epoch in range(1, EPOCHS + 1):
        for arm in ARMS:
            path = OUT / arm
            if (path / f"epoch{epoch}.json").exists():
                continue
            # The entire paired fit is one reserved job. Its CUDA context takes physical
            # memory after admission, including between arms, even after empty_cache().
            if device_at_admission is None or device_at_admission[0].type == "cpu":
                device_at_admission = select_device()
            dev, free = device_at_admission
            print(
                "Train", arm, "epoch", epoch, dev, "available bytes", free, flush=True
            )
            try:
                run_epoch(arm, sources[arm], ev, clean, epoch, dev, free, protocol)
            except torch.cuda.OutOfMemoryError:
                print("GPU allocator capped; resuming on CPU", arm, epoch, flush=True)
            if not (path / f"epoch{epoch}.json").exists():
                release()
                run_epoch(
                    arm,
                    sources[arm],
                    ev,
                    clean,
                    epoch,
                    torch.device("cpu"),
                    None,
                    protocol,
                )
            release()
        pp = {a: np.load(OUT / a / f"early{epoch}.npy") for a in ARMS}
        pp["equal"] = 0.5 * (
            ridge.zscore(pp["uniform"], lengths) + ridge.zscore(pp["adapted"], lengths)
        )
        early_curve[str(epoch)] = {
            a: float(ridge.score(lengths, ys, v).mean()) for a, v in pp.items()
        }
        json_out(OUT / "early-curve.json", early_curve)
        print("Paired early", epoch, early_curve[str(epoch)], flush=True)
    del sources, ev
    release()
    fits = {}
    for arm in ARMS:
        logs = [
            json.loads((OUT / arm / f"epoch{e}.json").read_text())
            for e in range(1, EPOCHS + 1)
        ]
        fits[arm] = {
            "protocol": protocol,
            "init_sha256": logs[0]["init_sha256"],
            "steps": logs[-1]["step"],
            "epochs": logs,
        }
        json_out(OUT / arm / "fit.json", fits[arm])
    if fits["uniform"]["init_sha256"] != fits["adapted"]["init_sha256"]:
        raise ValueError("Different initial weights")
    schedule = [("val", EPOCHS), ("test", EPOCHS)]
    if EPOCHS > 1:
        schedule.append(("val", 1))
    for split, e in schedule:
        if device_at_admission is None or device_at_admission[0].type == "cpu":
            device_at_admission = select_device()
        dev, _ = device_at_admission
        print("Inferring", split, "epoch", e, dev, flush=True)
        try:
            predict(split, dev, e)
        except torch.cuda.OutOfMemoryError:
            pass
        filename = f"{split}.npy" if e == EPOCHS else f"epoch{e}-{split}.npy"
        if any(not (OUT / a / filename).is_file() for a in ARMS):
            release()
            predict(split, torch.device("cpu"), e)
        release()


if __name__ == "__main__":
    run()
