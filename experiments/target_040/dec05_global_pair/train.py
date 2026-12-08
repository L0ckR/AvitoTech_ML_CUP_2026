"""Train the archived PairRanker on the exact global E125 adapted examples and optimizer groups."""

import gc
import hashlib
import json
import time
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split
from torch import nn

from ..dec04_neural.archive_model import ARCHIVE
from ..dec04_neural.content import RAW, ScoreLinear
from ..dec05_e125_packed.panel import cap_indices, cropped, digest, json_out
from ..dec05_e125_packed.train import losses, lr, state_hash, store
from ..dec05_e125_parity.archive import archive
from ..dec05_global_e125 import train as matched
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array

ROOT = matched.ROOT.parent / "dec05_global_pair"
OUT = (
    ROOT if matched.SIZE == 16384 else ROOT / f"scaled-{matched.SIZE}-e{matched.EPOCHS}"
)
STEPS_PER_EPOCH = matched.SIZE // matched.BATCH
TOTAL_STEPS = matched.EPOCHS * STEPS_PER_EPOCH
SHA = "b4a79e879460a0072b6f11d67a0d4dbc1af93defba9677d74db26b5151093659"
HISTORY = 128
MICRO = 8
CONFIG = {
    "width": 128,
    "heads": 4,
    "layers": 1,
    "dropout": 0.1,
    "p": 4,
    "dp": 32,
    "d": 16,
    "pool_heads": 2,
    "ctx_layers": 0,
    "twin": True,
    "cat_head": False,
    "explore": False,
    "aux_pos": True,
}


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        archive()
        from avito import model2

        name = "model-training/common/avito/model2.py"
        with ZipFile(ARCHIVE) as zipped:
            assert hashlib.sha256(zipped.read(name)).hexdigest() == SHA
        assert str(ARCHIVE) in model2.__file__
        self.ranker = model2.PairRanker(**CONFIG)
        last = self.ranker.head[-1]
        with torch.random.fork_rng(devices=[]):
            precise = ScoreLinear(last.in_features, last.out_features)
        precise.load_state_dict(last.state_dict())
        self.ranker.head[-1] = precise

    def forward(self, b, with_aux=False):
        device = b.candidate_mask.device
        x = {
            "c_vec": b.candidate_unit,
            "h_vec": b.history_unit,
            "user": b.user_unit,
            "c_cat": b.candidate_category,
            "h_cat": b.history_category,
            "h_type": b.history_event_type,
            "h_src": b.history_event_source,
            "c_pad": ~b.candidate_mask,
            "h_pad": ~b.history_mask,
            "c_num": b.candidate_numeric,
            "c_missing": b.candidate_no_embedding.float(),
            "h_rank": torch.arange(b.history_unit.shape[1], device=device)[None, :],
            "c_ctx": b.raw_context[:, None, :].expand(
                -1, b.candidate_mask.shape[1], -1
            ),
        }
        s = self.ranker(x).float()
        return (s, self.ranker.aux.float()) if with_aux else s


def length_context(meta):
    return torch.from_numpy(np.log1p(meta.select("M", "H").to_numpy()).astype("f4"))


def batch(data, ids, ctx, device, training):
    b = matched.move(data.gather(ids, with_positions=training), device)
    b.raw_context = ctx[ids].to(device)
    return b


def check_inputs(model, data, ctx, dev):
    original = torch.expm1(ctx).round().int().numpy()
    chosen = np.unique(
        [
            np.argmax(original[:, 0]),
            np.argmin(original[:, 1]),
            np.argmax(original[:, 1]),
        ]
    )
    b = batch(data, chosen, ctx, dev, True)
    m = b.candidate_mask.sum(1).cpu().numpy()
    h = b.history_mask.sum(1).cpu().numpy()
    np.testing.assert_array_equal(m, original[chosen, 0].clip(max=128))
    np.testing.assert_array_equal(h, original[chosen, 1].clip(max=HISTORY))
    assert (original[chosen, 0] > m).any() and (original[chosen, 1] > h).any()
    with torch.inference_mode():
        model.eval()
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            scores, aux = model(b, with_aux=True)
        assert torch.isfinite(scores).all() and torch.isfinite(aux).all()
        model.train()
    json_out(
        OUT / "input-check.json",
        {
            "original_M_H": original[chosen].tolist(),
            "c_ctx": b.raw_context.tolist(),
            "seen_M_H": np.column_stack((m, h)).tolist(),
            "device": str(dev),
            "min_score": scores.min().item(),
            "max_score": scores.max().item(),
        },
    )


def train(raw, ctx, dev, protocol):
    final = OUT / "fit.json"
    resume = OUT / "state.pt"
    if final.exists():
        assert json.loads(final.read_text())["protocol"] == protocol
        return
    torch.manual_seed(matched.SEED)
    model = Model().to(dev)
    init = state_hash(model)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.0001, fused=True
    )
    total = TOTAL_STEPS
    start = 0
    micro = MICRO
    cap_hashes = []
    times = []
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["protocol"] == protocol and state["initial"] == init
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        micro = state["micro"]
        cap_hashes = state["caps"]
        times = state["times"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"], dev)
    completed = start
    torch.cuda.reset_peak_memory_stats(dev)
    for epoch in range(start // STEPS_PER_EPOCH, matched.EPOCHS):
        t = time.monotonic()
        pick = cap_indices(raw, epoch)
        if len(cap_hashes) == epoch:
            cap_hashes.append(digest(pick))
        else:
            assert cap_hashes[epoch] == digest(pick)
        data = cropped(raw, pick)
        if epoch == 0 and not (OUT / "input-check.json").exists():
            check_inputs(model, data, ctx, dev)
        for j, g in enumerate(matched.groups(raw.feed_sizes, epoch)):
            step = epoch * STEPS_PER_EPOCH + j
            if step < start:
                continue
            opt.param_groups[0]["lr"] = lr(step, total)
            rng = torch.cuda.get_rng_state(dev)
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    for idx in np.array_split(g, len(g) // micro):
                        b = batch(data, idx, ctx, dev, True)
                        with torch.autocast(dev.type, dtype=torch.bfloat16):
                            loss = losses(model, b).sum() / len(g)
                        loss.backward()
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                model.ranker.aux = None
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.set_rng_state(rng, dev)
                micro //= 2
                print(
                    "retry optimizer group with smaller microbatch",
                    step,
                    micro,
                    flush=True,
                )
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            completed = step + 1
            if (step + 1) % 64 == 0 or step == 0:
                assert torch.isfinite(norm).item()
                if (step + 1) % STEPS_PER_EPOCH == 0:
                    times.append(round(time.monotonic() - t, 3))
                store(
                    resume,
                    {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "protocol": protocol,
                        "initial": init,
                        "step": step + 1,
                        "micro": micro,
                        "caps": cap_hashes,
                        "times": times,
                        "cpu": torch.get_rng_state(),
                        "gpu": torch.cuda.get_rng_state(dev),
                    },
                )
                print(
                    "step",
                    step + 1,
                    total,
                    "micro",
                    micro,
                    "reserved",
                    torch.cuda.max_memory_reserved(dev),
                    flush=True,
                )
    assert (
        completed == total and torch.cuda.max_memory_reserved(dev) <= matched.GPU_LIMIT
    )
    store(OUT / "epoch4.pt", model.state_dict())
    json_out(
        final,
        {
            "protocol": protocol,
            "steps": total,
            "initial": init,
            "cap_sha256": cap_hashes,
            "micro": micro,
            "epoch_seconds": times,
            "max_reserved": torch.cuda.max_memory_reserved(dev),
        },
    )


def predict(split, dev):
    file = OUT / f"{split}.npy"
    if file.exists():
        return
    meta = read_feeds(split)
    ctx = length_context(meta)
    cnt = int(meta["M"].sum())
    with patch(
        "avito_ranker.data.loader._inputs_on_device",
        return_value=torch.empty((cnt, 0), dtype=torch.float16),
    ):
        data = load_split(split, RAW, "cpu", HISTORY)
    model = Model().to(dev).eval()
    model.load_state_dict(
        torch.load(OUT / "epoch4.pt", map_location="cpu", weights_only=True)
    )
    out = np.full(cnt, np.nan, "f4")
    max_m = 0
    micro = MICRO
    with torch.inference_mode():
        for g in data.plan_batches(np.arange(data.n_feeds), MICRO * 320, MICRO):
            first = 0
            while first < len(g):
                sub = g[first : first + micro]
                try:
                    b = batch(data, sub, ctx, dev, False)
                    with torch.autocast(dev.type, dtype=torch.bfloat16):
                        pred = model(b)[b.candidate_mask].cpu().numpy()
                    rows = b.candidate_row[b.candidate_mask.cpu()].numpy()
                    assert len(rows) == int(meta["M"].to_numpy()[sub].sum())
                    out[rows] = pred
                    max_m = max(max_m, int(data.feed_sizes[sub].max()))
                    first += len(sub)
                    continue
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                model.ranker.aux = None
                gc.collect()
                torch.cuda.empty_cache()
                micro //= 2
                print(split, "reducing inference microbatch", micro, flush=True)
    assert np.isfinite(out).all() and max_m == meta["M"].max()
    write_array(file, out)
    json_out(
        OUT / f"{split}-receipt.json",
        {
            "rows": len(out),
            "feeds": len(meta),
            "max_original_M": max_m,
            "micro": micro,
            "sha256": digest(out),
            "reserved": torch.cuda.max_memory_reserved(dev),
        },
    )
    print("predicted", split, len(out), max_m, flush=True)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    meta, arms, manifest = matched.source_ids()
    ids = arms["adapted"]
    c = length_context(meta[ids])
    control = json.loads((matched.OUT / "adapted/fit.json").read_text())
    assert matched.SIZE in (16384, 65536) and matched.EPOCHS == 4
    assert all(control["protocol"][k] == v for k, v in manifest.items())
    assert control["steps"] == TOTAL_STEPS
    protocol = {
        "matched": control["protocol"],
        "source_sha256": digest(ids),
        "pair_archive": SHA,
        "architecture": CONFIG,
        "optimizer_batch": 64,
        "micro_start": MICRO,
        "epochs": 4,
        "history": HISTORY,
        "context": "log1p(original M), log1p(original H), before cap or history truncation",
        "candidate_cap_train": 128,
        "cap_and_batch_order": "identical shared functions and epoch seeds to global adapted E125",
        "rank_precise_head": "same FP32 final evaluation linear as E125",
        "allocator_max_bytes": matched.GPU_LIMIT,
    }
    json_out(OUT / "protocol.json", protocol)
    while True:
        dev, free = matched.select_device()
        if dev.type == "cuda":
            break
        print("waiting for safe free GPU memory", flush=True)
        time.sleep(10)
    print("device", dev, "free", free, flush=True)
    if not (OUT / "fit.json").exists():
        raw = compact_subset(
            meta, ids, RAW, torch.device("cpu"), HISTORY, scattered=True
        )
        train(raw, c, dev, protocol)
        del raw
        gc.collect()
        torch.cuda.empty_cache()
    for split in ("val", "test"):
        predict(split, dev)


if __name__ == "__main__":
    main()
