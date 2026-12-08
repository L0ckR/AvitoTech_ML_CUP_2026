"""One fixed randomized-feed fine-tune of both source E125 checkpoints, with buyer-blocked evaluation."""

import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..dec04_readout import ridge
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_e125.compare_96k import OUT as COMPARISON
from ..dec05_global_e125.scaled_train import release
from ..dec05_global_e125.train import (
    ARMS,
    ROOT,
    ArchiveRanker,
    eval_data,
    move,
    select_device,
)
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import save_progress, write_array

SOURCE = ROOT / "scaled-98304-e4"
OUT = ROOT.parent / "dec05_global_target_e125"
SEED = 512692
RATE = 0.00006


def protocol():
    report = json.loads((COMPARISON / "results.json").read_text())
    val, _, labels, test, _, masks, clean = split_data()
    n = val["M"].to_numpy()
    y = labels["target"].to_numpy()[np.repeat(clean, n)]
    uid = val["user_id"].to_numpy()
    fid = val["feed_id"].to_numpy()
    test_users = test["user_id"].to_numpy()
    fold = buyer_fold(uid, fid, 5)
    _, fit_ids, waves = temporal_split()
    allowed = np.isin(np.arange(len(n)), fit_ids)
    early_metric = {}
    for epoch in range(1, 5):
        nets = [np.load(SOURCE / arm / f"early{epoch}.npy") for arm in ARMS]
        logits = 0.5 * sum(ridge.zscore(x, n[clean]) for x in nets)
        early_metric[epoch] = ridge.score(n[clean], y, logits)
    phases = {}
    for k in range(-1, 5):
        name = "forward" if k == -1 else f"fold{k}"
        keep = allowed if k == -1 else allowed & (fold != k)
        held = waves["early"] | waves["late"] if k == -1 else (fold == k)
        tune = np.ones(clean.sum(), dtype=bool) if k == -1 else (fold[clean] != k)
        # Anonymous buyers have no cross-feed ID. Their own feed is still held out.
        held_users = np.r_[uid[held], test_users]
        overlaps = np.intersect1d(uid[keep & (uid > 0)], held_users[held_users > 0])
        if overlaps.size or np.any(keep & held) or np.any(keep & masks["late"]):
            raise ValueError(f"{name} leaks a held buyer or feed")
        scores = {str(e): float(d[tune].mean()) for e, d in early_metric.items()}
        epoch = max(scores, key=scores.get)
        folder = OUT / name
        folder.mkdir(exist_ok=True, parents=True)
        for tag, idx in (("fit", keep), ("held", held)):
            write_array(folder / f"{tag}-fidx.npy", np.flatnonzero(idx))
        phases[name] = {
            "fit": int(keep.sum()),
            "held": int(held.sum()),
            "tuning": int(tune.sum()),
            "fit_sha256": digest(np.flatnonzero(keep)),
            "held_sha256": digest(np.flatnonzero(held)),
            "known_fit_held_or_test_buyers_overlap": 0,
            "epoch": int(epoch),
            "checkpoint_scores": scores,
            "parent_sha256": {
                a: ridge.digest(SOURCE / a / f"epoch{epoch}.pt") for a in ARMS
            },
        }
    info = {
        "optimizer": "One epoch of all parameters, AdamW, constant LR, equal weight per feed, listwise click CE, no shown-position signal, 64 feeds/update, full candidate set.",
        "lr": RATE,
        "seed": SEED,
        "authorized_early_feeds": len(fit_ids),
        "source": report["sources"]["98304"]["history64"],
        "phases": phases,
        "forward_selection": "Select the neural source epoch on 2052 independent early buyers; no late clicks are used. Select the delivered frozen or fine-tuned quarter on this same early group.",
        "oof_selection": "For each of 5 known-buyer folds, select source epoch on clean early buyers outside the held fold. Only the chronologically permitted 7492 feeds outside held buyers contribute gradients.",
    }
    prior = OUT / "protocol.json"
    if prior.exists() and json.loads(prior.read_bytes()) != info:
        raise ValueError("Existing experiment has a different protocol")
    json_out(prior, info)
    print(
        "FIT PROTOCOL",
        {k: (r["fit"], r["held"], r["epoch"]) for k, r in phases.items()},
        flush=True,
    )


def train(model, data, ids, device):
    torch.manual_seed(SEED)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=RATE, weight_decay=0.0001, fused=device.type == "cuda"
    )
    rng = np.random.default_rng(SEED)
    # The same batches and dropout seed apply to both source arms.
    ix = ids[np.argsort(data.feed_sizes[ids], kind="stable")]
    groups = [rng.permutation(ix[i : i + 64]) for i in range(0, len(ix), 64)]
    total = torch.zeros((), device=device)
    model.train()
    for bnum in rng.permutation(len(groups)):
        group = groups[bnum]
        optimizer.zero_grad(set_to_none=True)
        step = max(1, min(16, 1536 // int(data.feed_sizes[group].max())))
        for start in range(0, len(group), step):
            b = move(data.gather(group[start : start + step]), device)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                logits = model(b).float().masked_fill(~b.candidate_mask, -1.0e4)
                y = b.target.float()
                loss = -(y * F.log_softmax(logits, dim=1)).sum(1) / y.sum(1).clamp_min(
                    1
                )
                objective = loss.sum() / len(group)
            objective.backward()
            total += loss.sum().detach()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
    return {
        "steps": len(groups),
        "click_ce": float(total) / len(ids),
        "last_grad": float(grad),
    }


def predict(models, data, ids, device):
    included = np.zeros(data.n_feeds, dtype=bool)
    included[ids] = True
    rows = np.repeat(included, data.feed_sizes)
    outputs = [np.full(data.n_candidates, np.nan, "f4") for _ in models]
    for model in models:
        model.eval()
    with torch.inference_mode():
        for group in data.plan_batches(ids, 3072, 32):
            batch = data.gather(group)
            ix = batch.candidate_row[batch.candidate_mask].numpy()
            b = move(batch, device)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                for out, model in zip(outputs, models, strict=True):
                    out[ix] = model(b)[b.candidate_mask].float().cpu().numpy()
    packed = [out[rows] for out in outputs]
    if not all(np.isfinite(s).all() for s in packed):
        raise ValueError("Unfilled held candidates")
    return packed


def run_arm(task, folder, arm, src, data, ids, device):
    base = ArchiveRanker().to(device)
    base.load_state_dict(torch.load(src, map_location="cpu", weights_only=True))
    checkpoint = folder / f"{arm}.pt"
    if task == "train":
        info = train(base, data, ids, device)
        save_progress(checkpoint, base.state_dict())
        return {**info, "checkpoint_sha256": ridge.digest(checkpoint)}
    expected = json.loads((folder / f"{arm}-train.json").read_bytes())[
        "checkpoint_sha256"
    ]
    if ridge.digest(checkpoint) != expected:
        raise ValueError("Tuned checkpoint hash mismatch")
    tuned = ArchiveRanker().to(device)
    tuned.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    # Running the frozen and tuned logits on the same batch controls padding/kernel differences.
    frozen, after = predict([base, tuned], data, ids, device)
    files = {}
    for kind, values in (("raw", frozen), ("ft", after)):
        p = folder / f"{arm}-{kind}-{task}.npy"
        write_array(p, values)
        files[kind] = ridge.digest(p)
    return {"predictions_sha256": files, "candidate_rows": len(after)}


def phase(name, task):
    folder = OUT / name
    spec = json.loads((OUT / "protocol.json").read_bytes())["phases"][name]
    marker = folder / f"{task}.json"
    if marker.is_file():
        return
    split = "test" if task == "test" else "val"
    data = eval_data(split)
    purpose = "fit" if task == "train" else "held"
    ids = np.load(folder / f"{purpose}-fidx.npy")
    if digest(ids) != spec[f"{purpose}_sha256"]:
        raise ValueError("The training or evaluation feeds changed")
    if task == "test":
        if name != "forward":
            raise ValueError("The test recipe uses both forward checkpoints")
        ids = np.arange(data.n_feeds)
    dev, free = select_device()
    if dev.type == "cpu" and torch.cuda.is_available():
        for _ in range(6):
            time.sleep(10)
            dev, free = select_device()
            if dev.type == "cuda":
                break
    print(name, task, dev, "physical bytes", free, flush=True)
    records = {}
    for arm in ARMS:
        receipt = folder / f"{arm}-{task}.json"
        if receipt.is_file():
            records[arm] = json.loads(receipt.read_bytes())
            continue
        src = SOURCE / arm / f"epoch{spec['epoch']}.pt"
        if ridge.digest(src) != spec["parent_sha256"][arm]:
            raise ValueError("Parent model hash mismatch")

        start = time.monotonic()
        try:
            rec = run_arm(task, folder, arm, src, data, ids, dev)
        except torch.cuda.OutOfMemoryError:
            rec = None
        if rec is None:
            release()
            dev = torch.device("cpu")
            rec = run_arm(task, folder, arm, src, data, ids, dev)
        records[arm] = {
            **rec,
            "device": str(dev),
            "initial_free": free,
            "seconds": round(time.monotonic() - start, 2),
        }
        json_out(receipt, records[arm])
        print(name, task, arm, records[arm], flush=True)
        release()
    json_out(marker, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["protocol", "train", "val", "test"])
    p.add_argument("name", nargs="?")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.task == "protocol":
        protocol()
    else:
        phase(args.name, args.task)
