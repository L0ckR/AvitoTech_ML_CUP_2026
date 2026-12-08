"""Adapt one E125 checkpoint on two fixed, equally sized train rosters."""

import gc
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds, rows_of_feeds
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.loss import mean_listwise_loss

from ..fdx_pilot.large_subset import compact_subset
from .archive_model import ArchiveRanker, cap_candidates
from .content import RAW
from .train import (
    OUT,
    SEED,
    evaluation_split,
    score,
    temporal_split,
    training_indices,
    write_array,
)


HOST = Path(
    os.environ.get(
        "AVITO_GPU_CACHE", "/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026"
    )
)
N = 24576
BATCH = 32


def insert_covis(split, ids, data, *, host=False):
    s = HOST / "dec04_bounded_covis"
    with np.load(s / f"{split}-roster.npz") as roster:
        permitted = roster["ids"]
        off = roster["off"]
    if split == "train":
        assert np.array_equal(
            permitted, training_indices(3151208, 630242, 20261202)[:630241]
        )
    ix = np.searchsorted(permitted, ids)
    assert np.array_equal(permitted[ix], ids) and np.array_equal(
        np.diff(off)[ix], data.feed_sizes
    )
    raw = np.load(s / f"{split}.npy", mmap_mode="r")
    assert raw.shape == (off[-1], 8)
    values = torch.empty(
        (data.n_candidates, 16), dtype=torch.float16, device="cpu" if host else data.device
    )
    start = np.r_[0, np.cumsum(data.feed_sizes)]
    for lo in range(0, len(ids), 2048):
        hi = min(lo + 2048, len(ids))
        sizes = data.feed_sizes[lo:hi]
        rows = rows_of_feeds(off[ix[lo:hi]], sizes)
        a = np.log1p(raw[rows].astype("f4"))
        offsets = start[lo:hi] - start[lo]
        center = a - np.repeat(
            np.add.reduceat(a, offsets, axis=0) / sizes[:, None], sizes, axis=0
        )
        std = np.maximum(
            np.sqrt(np.add.reduceat(center * center, offsets, axis=0) / sizes[:, None]),
            0.1,
        )
        z = center / np.repeat(std, sizes, axis=0)
        f = np.column_stack([a, z.clip(-6, 6)]).astype("f2")
        assert np.isfinite(f).all()
        values[start[lo] : start[hi]].copy_(torch.from_numpy(f))
    if host:
        from ..fdx16p20.encoder_memory import HostArray
        data.finetune_extras = HostArray(values.numpy(), data.device)
    else:
        data.finetune_extras = values


def attach_adapter(model):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        model.adapter = torch.nn.Sequential(
            torch.nn.Linear(17, 48), torch.nn.GELU(), torch.nn.Linear(48, 1)
        ).cuda()
        torch.nn.init.zeros_(model.adapter[-1].weight)
        torch.nn.init.zeros_(model.adapter[-1].bias)


def fine_tune(model, data, ids, random_order):
    rng = np.random.default_rng(SEED)
    groups = [
        {
            "params": [
                p for k, p in model.named_parameters() if not k.startswith("adapter.")
            ],
            "mult": 1.0,
        }
    ]
    if model.adapter is not None:
        groups.append({"params": model.adapter.parameters(), "mult": 8.0})
    optim = torch.optim.AdamW(groups, lr=0.0001, weight_decay=0.0001, fused=True)
    model.train()
    # Keep batches at 32 feeds. A local size sort only reduces padding, and both
    # arms see every feed exactly once and use exactly the same number of updates.
    blocks = rng.permutation(ids).reshape(-1, 512)
    plan = []
    for block in blocks:
        groups = block[np.argsort(data.feed_sizes[block], kind="stable")].reshape(
            -1, BATCH
        )
        plan.extend(groups[rng.permutation(len(groups))])
    assert len(plan) == N // BATCH and np.array_equal(
        np.sort(np.concatenate(plan)), np.sort(ids)
    )
    for step, feeds in enumerate(plan):
        b = data.gather(feeds, with_positions=True)
        cap_candidates(b)
        p_ranked = (1 - random_order[b.feed_index])[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            relevance = model(b)
            examined = relevance - 0.55 * p_ranked * torch.log1p(
                b.position.float().clamp_min(0) / 8
            )
            loss = mean_listwise_loss(examined, b.target, b.candidate_mask)
        lr = (
            0.0001
            * min(1.0, (1 + step) / 40)
            * (0.12 + 0.88 * (1 + math.cos(math.pi * step / len(plan))) / 2)
        )
        for group in optim.param_groups:
            group["lr"] = lr * group["mult"]
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optim.step()
        if step == 0 or (step + 1) % 256 == 0:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite loss at update {step}")
            print("update", step + 1, len(plan), value, flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    root = OUT.parent / "e125-density"
    root.mkdir(exist_ok=True)
    membership = np.load(HOST / "dec04_shift/arms.npz")
    density = np.load(HOST / "dec04_shift/density.npz")
    allowed = training_indices(3151208, 630242, 20261202)[:630241]
    arms = {name: membership[name] for name in ("uniform", "density")}
    assert all(
        len(np.unique(ids)) == len(ids) == N and np.isin(ids, allowed).all()
        for ids in arms.values()
    )
    union = np.union1d(*arms.values())
    arms["density-covis"] = arms["density"]
    val, _, waves = temporal_split()
    val_users = np.r_[
        val["user_id"].to_numpy(), read_feeds("test")["user_id"].to_numpy()
    ]
    meta = read_feeds("train")
    assert not np.isin(
        meta[union]["user_id"].to_numpy(), val_users[val_users > 0]
    ).any()
    source = OUT.parent / "e125-checkpoints" / "selected.pt"
    with source.open("rb") as io:
        source_hash = hashlib.file_digest(io, "sha256").hexdigest()
    estimate = np.searchsorted(density["ids"], union)
    assert np.array_equal(density["ids"][estimate], union)
    random_order = torch.as_tensor(density["prandom"][estimate], device="cuda")
    data = compact_subset(meta, union, RAW, torch.device("cuda"), 256, scattered=True)
    print(data.summary(), flush=True)
    metrics = {}
    for arm, membership in arms.items():
        folder = root / arm
        folder.mkdir(exist_ok=True)
        if all(
            (folder / f).is_file()
            for f in (
                "selected.pt",
                "source-val.npy",
                "source-test.npy",
                "source-metrics.json",
            )
        ):
            metrics[arm] = json.loads((folder / "source-metrics.json").read_text())
            continue
        torch.manual_seed(SEED)
        model = ArchiveRanker().cuda()
        model.load_state_dict(torch.load(source, weights_only=True))
        if arm == "density-covis":
            insert_covis("train", union, data)
            attach_adapter(model)
        ids = np.searchsorted(union, membership)
        print("training", arm, flush=True)
        fine_tune(model, data, ids, random_order)
        checkpoint = folder / "selected.pt"
        torch.save(model.state_dict(), checkpoint.with_suffix(".pending"))
        checkpoint.with_suffix(".pending").replace(checkpoint)
        for split in ("val", "test"):
            batch = evaluation_split(split, 256)
            if arm == "density-covis":
                insert_covis(split, np.arange(batch.n_feeds), batch)
            pred = score(model, batch)
            assert np.isfinite(pred).all() and len(pred) == batch.n_candidates
            write_array(folder / f"source-{split}.npy", pred)
            if split == "val":
                per_feed = ndcg_per_feed(
                    pred, batch.targets, batch.candidate_offsets, batch.feed_sizes
                )
                metrics[arm] = {k: float(per_feed[w].mean()) for k, w in waves.items()}
                metrics[arm]["all"] = float(per_feed.mean())
            del batch, pred
        print(arm, metrics[arm], flush=True)
        (folder / "source-metrics.json").write_text(json.dumps(metrics[arm], indent=2))
        del model
    del data
    gc.collect()
    torch.cuda.empty_cache()
    baseline = json.loads((source.parent / "source-metrics.json").read_text())
    receipt = {
        "arms": metrics,
        "comparison": "fixed one epoch on 24576 complete source feeds; 768 optimizer updates",
        "initial": baseline,
        "initial_weights_sha256": source_hash,
        "seed": SEED,
        "batch": BATCH,
        "steps": N // BATCH,
        "subset_sha256": {
            k: hashlib.sha256(v.astype("<i8")).hexdigest() for k, v in arms.items()
        },
        "union_feeds": len(union),
        "lr": 0.0001,
        "loss": "listwise click, production-order-weighted examination offset",
        "train_subset_source": str(HOST / "dec04_shift/arms.npz"),
        "bounded_covis": str(HOST / "dec04_bounded_covis/train.json"),
        "selected_on_early": max(metrics, key=lambda k: metrics[k]["early"]),
    }
    (root / "result.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
