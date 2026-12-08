"""Train paired ranking losses on the same positive and seven negatives per slate."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FEATURES = Path("/tmp/avito-all-shards-boost")
WORK = Path("/tmp/avito-full-list-sampling")
HERE = Path(__file__).resolve().parent
CATEGORIES = [5, 36, 37]
SEED = 42
BATCH = 2048
EPOCHS = 2


class Scorer(nn.Module):
    def __init__(self, mean, deviation):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("deviation", deviation)
        self.categories = nn.Embedding(130, 8)
        self.net = nn.Sequential(
            nn.Linear(84, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.position = nn.Embedding(1200, 1)
        nn.init.zeros_(self.position.weight)

    def forward(self, raw):
        numerical = ((raw.float() - self.mean) / self.deviation).clamp(-10, 10)
        ids = (raw[..., CATEGORIES].long() + 1).clamp(0, 129)
        embedded = self.categories(ids).flatten(-2)
        return self.net(torch.cat((numerical, embedded), dim=-1)).squeeze(-1).float()


def load_source(device):
    features, cells, indices, negatives = [], [], [], []
    offset = 0
    for split in ("old", "added"):
        table = np.load(FEATURES / split / "x.npy", mmap_mode="r")
        cell = np.load(FEATURES / split / "pos-cell.npy", mmap_mode="r")
        with np.load(WORK / (split + ".npz")) as archive:
            keep = archive["valid"]
            ix = archive["idx"][keep]
            n = archive["neg"][keep]
        assert (ix[:, 0] >= 0).all()
        assert np.array_equal((ix[:, 1:] >= 0).sum(1), np.minimum(n, 7))
        assert len(cell) == len(table) and cell.max() < 1200
        indices.append(np.where(ix >= 0, ix + offset, -1).astype("i4"))
        negatives.append(n)
        features.append(table)
        cells.append(cell)
        offset += len(table)
    sample = np.concatenate([np.asarray(x[::139], dtype="f4") for x in features])
    assert np.isfinite(sample).all() and np.abs(sample).max() < 65504
    assert sample[:, CATEGORIES].min() >= -1 and sample[:, CATEGORIES].max() <= 128
    mean = torch.from_numpy(sample.mean(0, dtype="f8").astype("f4")).to(device)
    dev = torch.from_numpy(sample.std(0, dtype="f8").clip(.001).astype("f4")).to(device)
    xdev = torch.empty((offset, sample.shape[1]), dtype=torch.float16, device=device)
    start = 0
    for table in features:
        for a in range(0, len(table), 65536):
            rows = table[a:a+65536]
            assert np.isfinite(rows).all() and np.abs(rows).max() < 65504
            xdev[start+a:start+a+len(rows)].copy_(torch.from_numpy(rows.copy()))
        start += len(table)
    return (
        xdev, torch.from_numpy(np.concatenate(cells).astype("i2")).to(device),
        torch.from_numpy(np.concatenate(indices)).to(device),
        torch.from_numpy(np.concatenate(negatives).astype("f4")).to(device), mean, dev
    )


def weights_for(negatives, valid, arm):
    if arm == "naive":
        return valid.float() / valid.sum(1, keepdim=True)
    near = negatives.clamp(max=3)
    sampled_uniform = (negatives - near).clamp(min=1, max=4)
    far_weight = ((negatives - near) / (sampled_uniform * negatives))[:, None]
    weights = torch.cat((negatives.reciprocal()[:, None].expand(-1, 3),
                         far_weight.expand(-1, 4)), dim=1)
    return weights * valid


@torch.inference_mode()
def predict(model, split, destination, device):
    model.eval()
    table = np.load(FEATURES / split / "x.npy", mmap_mode="r")
    scores = np.empty(len(table), dtype="f4")
    for a in range(0, len(table), 32768):
        block = torch.from_numpy(table[a:a+32768].copy()).to(device, dtype=torch.float16)
        scores[a:a+len(block)] = model(block).cpu().numpy()
    assert np.isfinite(scores).all() and scores.std() > 0
    np.save(destination, scores)


def fit(data, arm):
    x, position, rows, negatives, mean, dev = data
    device = x.device
    torch.manual_seed(SEED)
    model = Scorer(mean, dev).to(device)
    # The position effect has no inference path. Its scale is in log-odds units.
    opt = torch.optim.AdamW([
        {"params": [p for k,p in model.named_parameters() if k != "position.weight"], "lr": .001},
        {"params": model.position.parameters(), "lr": .007, "weight_decay": 0.},
    ], weight_decay=.001, fused=True)
    start = time.monotonic()
    schedule = []
    total = EPOCHS * math.ceil(len(rows) / BATCH)
    step = 0
    for epoch in range(EPOCHS):
        order = np.random.default_rng(SEED + epoch).permutation(len(rows)).astype("i4")
        digest = hashlib.sha256(order.tobytes()).hexdigest()
        order = torch.from_numpy(order).to(device)
        loss_total = torch.zeros((), device=device)
        for a in range(0, len(order), BATCH):
            take = order[a:a+BATCH]
            ix = rows[take]
            valid = ix[:, 1:] >= 0
            safe = ix.clamp_min(0)
            weights = weights_for(negatives[take], valid, arm)
            if a == 0:
                assert torch.allclose(weights.sum(1), torch.ones(len(ix), device=device), atol=1e-6)
            progress = step / max(1, total - 1)
            decay = .15 + .85 * (1 + math.cos(math.pi * progress)) / 2
            for group, rate in zip(opt.param_groups, (.001, .007)):
                group["lr"] = rate * decay
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score = model(x[safe]) + model.position(position[safe].long()).squeeze(-1)
            per_feed = (F.softplus(score[:,1:] - score[:,:1]) * weights).sum(1)
            loss = per_feed.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
            loss_total += per_feed.detach().sum()
            step += 1
        record = dict(epoch=epoch + 1, order_sha256=digest, mean_loss=loss_total.item()/len(rows))
        assert np.isfinite(record["mean_loss"])
        print(arm, record, flush=True)
        schedule.append(record)
    torch.save(model.state_dict(), WORK / (arm + ".pt"))
    predict(model, "val", WORK / (arm + "-val.npy"), device)
    return dict(epochs=schedule, steps=step, feeds=len(rows), seconds=time.monotonic()-start,
                parameters=sum(p.numel() for p in model.parameters()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict-test", choices=["naive", "importance"])
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    if args.predict_test:
        arm = args.predict_test
        state = torch.load(WORK / (arm+".pt"), map_location=device, weights_only=True)
        model = Scorer(state["mean"], state["deviation"]).to(device)
        model.load_state_dict(state)
        predict(model, "test", WORK / (arm+"-test.npy"), device)
        return
    print("Loading training data on", torch.cuda.get_device_name(),flush=True)
    data = load_source(device)
    print("Training",len(data[2]),"feeds with",len(data[0]),"feature rows",flush=True)
    result = {arm: fit(data, arm) for arm in ("naive", "importance")}
    for key in ("steps","feeds","parameters"):
        assert result["naive"][key] == result["importance"][key]
    for a,b in zip(result["naive"]["epochs"],result["importance"]["epochs"]):
        assert a["order_sha256"] == b["order_sha256"]
    (HERE / "training.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
