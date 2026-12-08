"""Score only source slates from buyers unseen by the opposing frozen 64k E125."""

import gc
import json
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from ..dec04_neural.archive_model import ArchiveRanker
from ..dec04_neural.content import RAW
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_e125.mixed_scale import SCALED
from ..dec05_global_e125.train import move
from ..dec05_global_panel.panel import ARMS
from ..dec05_global_scaled_history.panel import OUT as BANK, arms
from ..fdx_pilot import blend
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array

OUT = BANK.parent / "dec05_global_crossfit_stack"
GPU_LIMIT = 768 * 1024**2
OTHER = {"adapted": "uniform", "uniform": "adapted"}


def choose():
    if torch.cuda.is_available():
        try:
            physical = (
                int(
                    subprocess.check_output(
                        [
                            shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi",
                            "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=5,
                    ).strip()
                )
                * 1024**2
            )
            free, total = torch.cuda.mem_get_info()
            free = min(free, physical)
            if free >= int(3.5 * 1024**3):
                torch.cuda.set_per_process_memory_fraction(GPU_LIMIT / total)
                return torch.device("cuda"), free
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
    return torch.device("cpu"), None


def predict(data, wts, dev):
    m = ArchiveRanker().to(dev).eval()
    m.load_state_dict(torch.load(wts, map_location="cpu", weights_only=True))
    out = np.full(data.n_candidates, np.nan, "f4")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    plans = data.plan_batches(np.arange(data.n_feeds), 3072, 32)
    with torch.inference_mode():
        for g in plans:
            batch = data.gather(g)
            idx = batch.candidate_row[batch.candidate_mask].numpy()
            batch.target = None
            batch.position = None
            b = move(batch, dev)
            with torch.autocast(
                dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ):
                out[idx] = m(b)[b.candidate_mask].float().cpu().numpy()
    assert np.isfinite(out).all()
    peak = torch.cuda.max_memory_reserved() if dev.type == "cuda" else 0
    assert peak <= GPU_LIMIT
    return out, peak


def run():
    if (OUT / "source.json").exists():
        return
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    tab = read_feeds("train")
    u = tab["user_id"].to_numpy()
    n = tab["M"].to_numpy()
    ts = tab["timestamp"].to_numpy()
    source = arms()
    v = [read_feeds(s) for s in ("val", "test")]
    evals = np.unique(np.r_[v[0]["user_id"].to_numpy(), v[1]["user_id"].to_numpy()])
    known = evals[evals > 0]
    envelope = json.loads((BANK / "panel.json").read_text())
    proto = json.loads((SCALED / "protocol.json").read_text())
    assert envelope["arm_sha256"] == proto["source_fidx_sha256"]
    assert ts[np.r_[*source.values()]].max() < min(f["timestamp"].min() for f in v)
    rep = dict(
        training_feeds_per_teacher=65536,
        raw_candidate_slates=True,
        history_limit=256,
        loss_scale=1.0,
        source_budget=envelope,
        arms={},
    )
    for arm in ARMS:
        folder = OUT / arm
        folder.mkdir(exist_ok=True)
        teacher = OTHER[arm]
        wts = SCALED / teacher / "epoch4.pt"
        trained = source[teacher]
        ids = source[arm]
        banned = np.unique(np.r_[known, u[trained][u[trained] > 0]])
        take = ids[~np.isin(u[ids], banned)]
        assert (
            len(take) > 0
            and not np.isin(u[take], banned).any()
            and not np.intersect1d(take, trained).size
        )
        assert digest(trained) == proto["source_fidx_sha256"][teacher]
        report = dict(
            teacher=teacher,
            checkpoint_sha256=blend.sha256(wts),
            heldout_before=len(ids),
            heldout_feeds=len(take),
            excluded_slates=len(ids) - len(take),
            shared_known_buyers=int(
                len(np.intersect1d(np.unique(u[trained][u[trained] > 0]), u[ids]))
            ),
            heldout_sha256=digest(take),
            teacher_fit_sha256=digest(trained),
            known_teacher_buyer_overlap=0,
            known_eval_buyer_overlap=0,
            source_fidx_overlap=0,
            rows=int(n[take].sum()),
        )
        if (folder / "source.json").exists():
            prev = json.loads((folder / "source.json").read_text())
            assert all(prev[k] == v for k, v in report.items())
            rep["arms"][arm] = prev
            continue
        write_array(folder / "fidx.npy", take)
        print("pack cross-fit", arm, report, flush=True)
        start = time.monotonic()
        data = compact_subset(tab, take, RAW, torch.device("cpu"), 256, scattered=True)
        np.testing.assert_array_equal(data.feed_sizes, n[take])
        device, free = choose()
        print("infer cross-fit", arm, device, free, flush=True)
        failed = False
        try:
            out, peak = predict(data, wts, device)
        except torch.cuda.OutOfMemoryError:
            failed = True
        if failed:
            gc.collect()
            torch.cuda.empty_cache()
            device = torch.device("cpu")
            out, peak = predict(data, wts, device)
        write_array(folder / "opposite-source.npy", out)
        report.update(
            seconds=time.monotonic() - start,
            device=str(device),
            physical_free_at_start=free,
            peak_cuda_reserved=peak,
            cap_bytes=GPU_LIMIT,
            predictions_sha256=digest(out),
        )
        json_out(folder / "source.json", report)
        rep["arms"][arm] = report
        del data, out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    for p in (OUT / "source.json", Path(__file__).with_name("source.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
