"""Train two full E125 networks from the same random weights, changing only logical batches."""

import gc
import json
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from avito_ranker.data.loader import plan_batches
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_neural.archive_model import ArchiveRanker
from ..dec04_neural.train import evaluation_split, score
from ..fdx_pilot.train import write_array
from ..dec05_e125_parity.archive import archive
from ..dec05_native_trajectory.evaluate import split_data
from .panel import OUT, SEED, EPOCHS, cropped, digest, json_out, load_pack

ARMS = ("current", "archive")
MICRO_TOKENS = 8192
WARMUP = 0.016
RATE = 0.001


def schedules(rawsize, net):
    ix = np.arange(len(rawsize))
    rng = np.random.default_rng(SEED)
    current = [plan_batches(rawsize, ix, 8192, 128, True, rng) for _ in range(EPOCHS)]
    packed = net.TokenBatches(rawsize.clip(max=128), 20000, True, SEED)
    arc = [[np.asarray(z, "i8") for z in packed] for _ in range(EPOCHS)]
    for epochs in (current, arc):
        for groups in epochs:
            np.testing.assert_array_equal(np.sort(np.concatenate(groups)), ix)
    return dict(current=current, archive=arc)


def micro(groups, n, max_tokens=MICRO_TOKENS, max_feeds=128):
    """Both arms use identical physical size limits; do not reorder the optimizer's logical batch."""
    padded = (n[groups] + 15) // 16 * 16
    start = 0
    m = 0
    for i, size in enumerate(padded):
        m = max(m, int(size))
        if i > start and (m * (i - start + 1) > max_tokens or i - start >= max_feeds):
            yield groups[start:i]
            start = i
            m = int(size)
    if start < len(groups):
        yield groups[start:]


def losses(model, b):
    s, aux = model(b, with_aux=True)
    mask = b.candidate_mask
    y = b.target.float()
    counts = y.sum(1)
    if b.device.type == "cpu" and not torch.all(counts > 0):
        raise ValueError("Missing source clicks")
    logp = F.log_softmax(s.float().masked_fill(~mask, -1e4), 1)
    click = -(y * logp).sum(1) / counts.clamp_min(1)
    pp = F.softmax(
        (-torch.log1p(b.position.float().clamp_min(0))).masked_fill(~mask, -1e4), 1
    )
    pos = -(pp * F.log_softmax(aux.float().masked_fill(~mask, -1e4), 1)).sum(1)
    return click + 0.30 * pos


def backward(model, data, groups, parts):
    total = torch.zeros((), device=data.device)
    for sub in parts:
        b = data.gather(sub, with_positions=True)
        with torch.autocast(
            data.device.type, dtype=torch.bfloat16, enabled=data.device.type == "cuda"
        ):
            loss = losses(model, b).sum() / len(groups)
        loss.backward()
        total += loss.detach()
    return total


def lr(step, tot):
    u = step / tot
    return RATE * min((step + 1) / (tot * WARMUP), 0.5 * (1 + math.cos(math.pi * u)))


def state_hash(model):
    import hashlib

    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def store(path, value):
    temp = path.with_suffix(".pending")
    torch.save(value, temp)
    temp.replace(path)


def train_arm(name, epochs, raw, early, early_ids, metadata):
    target = OUT / name
    target.mkdir(exist_ok=True)
    done = target / "fit.json"
    resume = target / "state.pt"
    if done.exists():
        if json.loads(done.read_text())["protocol"] != metadata:
            raise ValueError("Wrong protocol on completed arm")
        return
    torch.manual_seed(SEED)
    model = ArchiveRanker().to(raw.device)
    initial = state_hash(model)
    opt = torch.optim.AdamW(
        model.parameters(), lr=RATE, weight_decay=0.0001, fused=True
    )
    total = sum(map(len, epochs))
    step = 0
    curve = {}
    times = {}
    first = 0
    if resume.is_file():
        prior = torch.load(resume, map_location="cpu", weights_only=True)
        if prior["protocol"] != metadata or prior["initial"] != initial:
            raise ValueError("Wrong resume state")
        model.load_state_dict(prior["model"])
        opt.load_state_dict(prior["opt"])
        step, curve, times, first = (
            prior["step"],
            prior["curve"],
            prior["times"],
            prior["half"],
        )
        torch.set_rng_state(prior["cpu"])
        torch.cuda.set_rng_state(prior["gpu"], raw.device)
    sizes = early.feed_sizes[early_ids]
    ermap = np.repeat(np.isin(np.arange(early.n_feeds), early_ids), early.feed_sizes)
    ey = early.targets[ermap]
    torch.cuda.reset_peak_memory_stats()
    for epoch, batches in enumerate(epochs):
        if 2 * (epoch + 1) <= first:
            continue
        choice = np.load(OUT / f"cap-{epoch}.npy", mmap_mode="r")
        if digest(choice) != metadata["panel"]["cap_sha256"][epoch]:
            raise ValueError("Cap file changed")
        data = cropped(raw, choice)
        pivot = len(batches) // 2
        for half, sl in enumerate((batches[:pivot], batches[pivot:])):
            milestone = epoch * 2 + half + 1
            if milestone <= first:
                continue
            begin = time.monotonic()
            model.train()
            for group in sl:
                opt.param_groups[0]["lr"] = lr(step, total)
                opt.zero_grad(set_to_none=True)
                loss = backward(model, data, group, micro(group, data.feed_sizes))
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
                if step % 200 == 0 or step == 1:
                    if not torch.isfinite(norm).item():
                        raise ValueError("Nonfinite gradient")
                    print(name, step, total, float(loss), flush=True)
            if not torch.isfinite(norm).item():
                raise ValueError("Nonfinite gradient")
            pred = score(model, early, early_ids)[ermap]
            curve[str(milestone)] = float(
                ndcg_per_feed(pred, ey, sizes.cumsum() - sizes, sizes).mean()
            )
            times[str(milestone)] = round(time.monotonic() - begin, 3)
            store(target / f"half-{milestone}.pt", model.state_dict())
            store(
                resume,
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    half=milestone,
                    step=step,
                    curve=curve,
                    times=times,
                    protocol=metadata,
                    initial=initial,
                    cpu=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state(raw.device),
                ),
            )
            print(
                name,
                "half",
                milestone,
                curve[str(milestone)],
                times[str(milestone)],
                flush=True,
            )
        del data
    if step != total:
        raise ValueError("Incomplete training")
    json_out(
        done,
        dict(
            protocol=metadata,
            init_sha256=initial,
            steps=step,
            early_curve=curve,
            best_half=int(max(curve, key=curve.get)),
            seconds_each_half=times,
            peak_gpu_reserved=int(torch.cuda.max_memory_reserved()),
            peak_gpu_allocated=int(torch.cuda.max_memory_allocated()),
        ),
    )


def predict_all(device):
    arms = {arm: json.loads((OUT / arm / "fit.json").read_text()) for arm in ARMS}
    if arms["archive"]["init_sha256"] != arms["current"]["init_sha256"]:
        raise ValueError("Mismatched initializations")
    for split in ("val", "test"):
        ev = evaluation_split(split, 256)
        model = ArchiveRanker().to(device)
        for arm, r in arms.items():
            for tag, hh in [("selected", r["best_half"]), ("last", 2 * EPOCHS)]:
                if tag == "last" and split == "test":
                    continue
                path = OUT / arm / f"{tag}-{split}.npy"
                if path.exists():
                    continue
                model.load_state_dict(
                    torch.load(
                        OUT / arm / f"half-{hh}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                v = score(model, ev)
                if v.shape != (ev.n_candidates,) or not np.isfinite(v).all():
                    raise ValueError("Unaligned output")
                write_array(path, v)
        del model, ev
        torch.cuda.empty_cache()


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    _, _, _, _, _, _, clean = split_data()
    early_ids = np.flatnonzero(clean)
    raw = load_pack(device)
    _, net, cfg, hashes = archive()
    plans = schedules(raw.feed_sizes, net)
    metadata = dict(
        panel=json.loads((OUT / "panel.json").read_text()),
        seed=SEED,
        epochs=EPOCHS,
        model=cfg["model"],
        archive_model_sha256=hashes["model-training/common/avito/model.py"],
        optimizer="AdamW, clip global grad norm once per logical step, wd=1e-4",
        lr=RATE,
        warmup_fraction=WARMUP,
        scheduler="Shared cosine to zero, warmup fraction 0.016 approximates 200 updates in the archive 5-epoch common20 schedule.",
        loss="mean per positive slate of click CE + 0.30 * CE to normalized (1+pos)^-1",
        dtype="BF16 train and predict with final relevance layer FP32 at inference",
        cap=128,
        physical_max_tokens=MICRO_TOKENS,
        physical_max_feeds=128,
        selection="Max official-equivalent NDCG on 2052 earlier buyer-separated validation slates every half epoch.",
        early_feeds=len(early_ids),
        early_fidx_sha256=digest(early_ids),
    )
    early = evaluation_split("val", 256)
    for arm in ARMS:
        train_arm(arm, plans[arm], raw, early, early_ids, metadata)
        gc.collect()
        torch.cuda.empty_cache()
    del early, raw
    gc.collect()
    torch.cuda.empty_cache()
    predict_all(device)


if __name__ == "__main__":
    main()
