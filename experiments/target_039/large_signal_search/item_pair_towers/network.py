"""Learn normalized directed item towers using reciprocal assignment of real transitions."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import HERE, WORK, RAW_TRAIN, embeddings

BATCH = 8192
STAGES = [(0, 8192), (8192, 32768), (32768, None)]
SEED = 524713
TEMPERATURE = 0.10


class Towers(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(128, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.proj = nn.ModuleList([nn.Linear(128, 64), nn.Linear(128, 64)])
        self.skip = nn.ModuleList(
            [nn.Linear(128, 64, bias=False), nn.Linear(128, 64, bias=False)]
        )

    def encode(self, x, side):
        y = F.normalize(x.float(), dim=-1)
        return F.normalize(
            self.proj[side](self.shared(y * math.sqrt(128)))
            + self.skip[side](y * math.sqrt(128)),
            dim=-1,
        )

    def direction(self, raw):
        n = raw.shape[0]
        joined = raw.reshape(n * 4, 128)
        x = self.encode(joined, 0).reshape(n, 4, -1)
        y = self.encode(joined, 1).reshape(n, 4, -1)
        f = ((x[:, 0] - x[:, 2]) * (y[:, 1] - y[:, 3])).sum(-1)
        r = ((x[:, 1] - x[:, 3]) * (y[:, 0] - y[:, 2])).sum(-1)
        return (f - r).float()

    def difference(self, raw):
        # Four rows per sample are A,B,C,D, with the two observed transitions A→B and C→D.
        n = raw.shape[0]
        a, c = self.encode(torch.cat((raw[:, 0], raw[:, 2])), 0).split(n)
        b, d = self.encode(torch.cat((raw[:, 1], raw[:, 3])), 1).split(n)
        return ((a - c) * (b - d)).sum(dim=-1).float()


def setup():
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(SEED)
    real = Towers().cuda()
    sham = Towers().cuda()
    sham.load_state_dict(real.state_dict())
    return {"real": real, "sham": sham}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", action="store_true")
    args = parser.parse_args()
    family = "direction" if args.direction else "neural"
    begin = time.monotonic()
    models = setup()
    optim = {
        k: torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, fused=True)
        for k, net in models.items()
    }
    source = embeddings(RAW_TRAIN)
    files = [np.load(WORK / f"train/{j:03}.npy", mmap_mode="r") for j in range(512)]
    folder = WORK / family
    folder.mkdir(exist_ok=True)
    total_steps = sum(
        math.ceil(len(f[lo:hi]) / BATCH) for lo, hi in STAGES for f in files
    )
    count = 0
    seen = 0
    record = []
    fits = {"real": 0.0, "sham": 0.0}
    rg = np.random.default_rng(SEED)
    for stage, (lo, hi) in enumerate(STAGES):
        start = time.monotonic()
        for nj, j in enumerate(rg.permutation(len(files))):
            f = files[j][lo:hi]
            for k in range(0, len(f), BATCH):
                indices = f[k : k + BATCH, :4]
                data = torch.from_numpy(source[indices]).to("cuda")
                # One matched placebo outcome per quartet; both buyers and all products remain identical.
                bit = torch.from_numpy(
                    (rg.integers(2, size=len(indices), dtype="i1") * 2 - 1).astype("f4")
                ).cuda()
                for name, net in models.items():
                    opt = optim[name]
                    lr = (
                        0.001
                        * min(1.0, (count + 1) / 64)
                        * (
                            0.15
                            + 0.85 * (1 + math.cos(math.pi * count / total_steps)) * 0.5
                        )
                    )
                    for g in opt.param_groups:
                        g["lr"] = lr
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = (
                            net.direction(data)
                            if args.direction
                            else net.difference(data)
                        ) / TEMPERATURE
                    objective = F.softplus(-z if name == "real" else -bit * z).mean()
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    fits[name] += float(objective.detach()) * len(indices)
                seen += len(indices)
                count += 1
            if nj % 64 == 63:
                print(
                    "stage",
                    stage,
                    "shards",
                    nj + 1,
                    "quartets",
                    seen,
                    "sec",
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )
        for name, net in models.items():
            torch.save(
                {k: v.detach().cpu() for k, v in net.state_dict().items()},
                folder / f"{name}-{stage}.pt",
            )
        info = dict(
            stage=stage,
            total_steps=count,
            cumulative_quadruplets=seen,
            mean_loss={k: l / seen for k, l in fits.items()},
            stage_seconds=time.monotonic() - start,
        )
        record.append(info)
        (HERE / f"{family}-training.json").write_text(
            json.dumps(
                dict(
                    device=torch.cuda.get_device_name(0),
                    parameters=sum(p.numel() for p in models["real"].parameters()),
                    stages=record,
                ),
                indent=2,
            )
            + "\n"
        )
    expected = sum(len(f) for f in files)
    assert seen == expected and count == total_steps
    print(record, flush=True)


if __name__ == "__main__":
    main()
