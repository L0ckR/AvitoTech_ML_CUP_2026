"""Train the score of every sampled listing from the same event channels, producing all official scores."""

import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stage import HERE, WORK

ARMS = ["native", "real", "sham"]
SEED = 18753
BATCH = 768
EPOCHS = 4
CHANNELS = {"native": [0, 0, 0], "real": [0, 1, 2], "sham": [0, 3, 4]}


class Ranker(nn.Module):
    def __init__(self, mean, dev):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("dev", dev)
        self.register_buffer(
            "recency", torch.log1p(torch.arange(32, dtype=torch.float32)) / math.log(33)
        )
        self.categories = nn.Embedding(130, 8)
        self.action = nn.Embedding(132, 4)
        self.channel = nn.Embedding(132, 4)
        self.event = nn.Sequential(
            nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU()
        )
        self.attention = nn.Linear(16, 2)
        self.score = nn.Sequential(
            nn.Linear(84 + 48, 96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        self.position = nn.Embedding(1200, 1)
        nn.init.zeros_(self.position.weight)

    def forward(self, base, sim, hcat, htype, hsource):
        # No candidate slot, other candidates, or sampled index enter this score.
        valid = sim[:, 0] != -128
        s = (sim.float() / 127).transpose(1, 2)
        w, d, r = s.unbind(-1)
        m = hcat == base[:, 5, None]
        numer = torch.stack(
            (w, d, r, d - r, w * d, w * w, m.float(), self.recency.expand_as(w)), dim=-1
        )
        vec = self.event(
            torch.cat(
                (
                    numer,
                    self.action((htype.long() + 1).clamp(0, 131)),
                    self.channel((hsource.long() + 1).clamp(0, 131)),
                ),
                dim=-1,
            )
        )
        weights = self.attention(vec).float().masked_fill(~valid[:, :, None], -10000.0)
        weights = torch.softmax(weights, dim=1) * valid[:, :, None]
        attention = torch.bmm(weights.transpose(1, 2).to(vec.dtype), vec).flatten(1)
        vmax = vec.masked_fill(~valid[:, :, None], -1000.0).amax(1)
        vmax = torch.where(valid.any(1, keepdim=True), vmax, 0.0)
        emb = self.categories((base[:, [5, 36, 37]].long() + 1).clamp(0, 129)).flatten(
            1
        )
        x = ((base.float() - self.mean) / self.dev).clamp(-10, 10)
        features = self.score[:-1](torch.cat((x, emb, attention, vmax), dim=1))
        with torch.autocast("cuda", enabled=False):
            return self.score[-1](features.float()).squeeze(1)


def data(split):
    folder = WORK / split
    load = lambda k: np.load(folder / (k + ".npy"), mmap_mode="r")
    size = load("size")
    n = len(size)
    with torch.device("cpu"):

        def tensor(a):
            return torch.from_numpy(np.array(a)).to("cuda")

        d = {
            k: tensor(load(k))
            for k in ("base", "sim", "hcat", "htype", "hsource", "pos")
        }
        d["pos"] = d["pos"].to(torch.int16)
        off = np.r_[0, np.cumsum(size)]
        owner = np.repeat(np.arange(n, dtype="i4"), size)
        d["owner"] = tensor(owner)
        if split == "source":
            seq = np.arange(8)
            rows = off[:-1, None] + seq[None, :]
            valid = seq[None, :] < size[:, None]
            d["rows"] = tensor(np.where(valid, rows, -1).astype("i4"))
            labels = load("target")
            assert np.all(labels[rows[:, 0]] == 1) and labels.sum() == n
            timecol = load("timestamp")
            cut = np.quantile(timecol, 0.9, method="lower")
            d["fit"] = np.flatnonzero(timecol <= cut)
            d["hold"] = np.flatnonzero(timecol > cut)
            assert len(d["hold"]) >= 0.09 * n
            # Standardization sees all valid offered items in sampled training feeds in the same proportion.
            sample = load("base")[rows[d["fit"][::103]][valid[d["fit"][::103]]]].astype(
                "f4"
            )
            d["mean"] = tensor(sample.mean(0, dtype="f8").astype("f4"))
            d["dev"] = tensor(sample.std(0, dtype="f8").clip(0.001).astype("f4"))
            d["cutoff"] = int(cut)
        d["n"] = len(owner)
    return d


def score_rows(model, d, j, ix):
    owners = d["owner"][ix]
    sim = d["sim"][ix][:, j]
    return model(
        d["base"][ix], sim, d["hcat"][owners], d["htype"][owners], d["hsource"][owners]
    )


@torch.inference_mode()
def predict(model, d, j):
    model.eval()
    out = np.empty(d["n"], "f4")
    for a in range(0, d["n"], 8192):
        ix = torch.arange(a, min(a + 8192, d["n"]), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = score_rows(model, d, j, ix)
        out[a : a + len(ix)] = s.cpu().numpy()
    assert np.isfinite(out).all()
    return out


@torch.inference_mode()
def source_eval(model, d, j):
    model.eval()
    correct = total = rank1 = logloss = 0.0
    for a in range(0, len(d["hold"]), BATCH):
        feed = torch.from_numpy(d["hold"][a : a + BATCH]).cuda()
        ix = d["rows"][feed]
        valid = ix >= 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            safe = ix.clamp_min(0)
            u = score_rows(model, d, j, safe.flatten()).reshape(ix.shape)
            s = u + model.position(d["pos"][safe].long()).squeeze(-1)
        s = s.masked_fill(~valid, -10000.0)
        logloss += F.cross_entropy(
            s, torch.zeros(len(ix), device="cuda", dtype=torch.long), reduction="sum"
        ).item()
        margin = s[:, :1] - s[:, 1:]
        v = valid[:, 1:]
        correct += (
            (((margin > 0).float() + 0.5 * (margin == 0)) * v / v.sum(1, keepdim=True))
            .sum()
            .item()
        )
        rank1 += (margin.min(1).values > 0).sum().item()
        total += len(ix)
    return dict(
        feeds=int(total),
        pairwise=correct / total,
        top1=rank1 / total,
        logloss=logloss / total,
    )


def fit(arm, d, val):
    start = time.monotonic()
    torch.manual_seed(SEED)
    model = Ranker(d["mean"], d["dev"]).cuda()
    opt = torch.optim.AdamW(
        [
            {
                "params": [
                    p for k, p in model.named_parameters() if k != "position.weight"
                ],
                "lr": 0.001,
            },
            {"params": model.position.parameters(), "lr": 0.008, "weight_decay": 0.0},
        ],
        weight_decay=0.002,
        fused=True,
    )
    j = CHANNELS[arm]
    fit = d["fit"]
    record = []
    total = math.ceil(len(fit) / BATCH) * EPOCHS
    step = 0
    for epoch in range(EPOCHS):
        model.train()
        seq = np.random.default_rng(SEED + epoch).permutation(fit).astype("i4")
        hash_ = hashlib.sha256(seq.tobytes()).hexdigest()
        seq = torch.from_numpy(seq).cuda()
        cumulative = torch.zeros((), device="cuda")
        for a in range(0, len(seq), BATCH):
            q = seq[a : a + BATCH]
            ix = d["rows"][q]
            valid = ix >= 0
            safe = ix.clamp_min(0)
            rate = 0.12 + 0.88 * (1 + math.cos(math.pi * step / max(total - 1, 1))) / 2
            for g, lr in zip(opt.param_groups, (0.001, 0.008)):
                g["lr"] = rate * lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = score_rows(model, d, j, safe.flatten()).reshape(
                    ix.shape
                ) + model.position(d["pos"][safe].long()).squeeze(-1)
            s = s.masked_fill(~valid, -10000.0)
            objective = F.cross_entropy(
                s, torch.zeros(len(q), device="cuda", dtype=torch.long)
            )
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            cumulative += objective.detach() * len(q)
            step += 1
        record.append(
            dict(
                epoch=epoch + 1,
                training_loss=float(cumulative.item() / len(seq)),
                order_sha256=hash_,
            )
        )
        print(
            arm,
            record[-1]["epoch"],
            record[-1]["training_loss"],
            round(time.monotonic() - start),
            flush=True,
        )
    torch.save(model.state_dict(), WORK / (arm + ".pt"))
    z = source_eval(model, d, j)
    np.save(WORK / (arm + "-val.npy"), predict(model, val, j))
    return dict(
        fit=len(fit),
        held=z,
        steps=step,
        seconds=time.monotonic() - start,
        epochs=record,
        parameters=sum(p.numel() for p in model.parameters()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.test:
        test = data("test")
        for arm in ("native", "real"):
            state = torch.load(
                WORK / (arm + ".pt"), weights_only=True, map_location="cuda"
            )
            m = Ranker(state["mean"], state["dev"]).cuda()
            m.load_state_dict(state)
            np.save(WORK / (arm + "-test.npy"), predict(m, test, CHANNELS[arm]))
        return
    d = data("source")
    val = data("val")
    report = dict(
        source_boundary=d["cutoff"],
        seed=SEED,
        batch=BATCH,
        device=torch.cuda.get_device_name(0),
        results={},
    )
    for arm in ARMS:
        report["results"][arm] = fit(arm, d, val)
        (HERE / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    ref = report["results"]["native"]
    for o in report["results"].values():
        assert o["steps"] == ref["steps"] and o["parameters"] == ref["parameters"]
        assert [e["order_sha256"] for e in o["epochs"]] == [
            e["order_sha256"] for e in ref["epochs"]
        ]


if __name__ == "__main__":
    main()
