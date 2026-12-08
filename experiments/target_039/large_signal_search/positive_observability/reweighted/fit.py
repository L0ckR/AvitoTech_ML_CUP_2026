"""Shared convex ListNet readouts on complete source slates; source nuisance is omitted at inference."""

import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from .stage import WORK, dump

VAL = Path("/tmp/avito-sequence-choice-pilot")
ARMS = ("normal", "real", "sham", "real_mixed", "sham_mixed")
DRAW = np.random.default_rng(170374)
NCAT = 128
NCELL = 1200
RIDGE = 0.03


def project(source, mean, sd, matrix):
    z = np.clip((np.asarray(source) - mean) / sd, -6, 6)
    quadratic = (z[:, :10] ** 2).clip(0, 16) / 2
    return np.column_stack([z, quadratic, np.tanh(z @ matrix)])


def slices(n, size=8192):
    return (slice(i, min(i + size, n)) for i in range(0, n, size))


def to_gpu(array, dtype=torch.float64):
    return torch.as_tensor(array, dtype=dtype, device="cuda")


class Source:
    def __init__(self, raw, meta, mean, sd, proj):
        self.n = len(raw)
        self.off = meta["offset"].astype("i8")
        self.size = np.diff(self.off)
        self.q = len(self.size)
        self.group = to_gpu(np.repeat(np.arange(self.q), self.size), torch.long)
        self.start = to_gpu(self.off[:-1], torch.long)
        self.length = to_gpu(self.size, torch.long)
        self.cat = to_gpu(meta["cat"].astype("i8"), torch.long)
        self.cell = to_gpu(meta["cell"].astype("i8"), torch.long)
        last = np.maximum.reduceat(meta["pos"], self.off[:-1])
        self.ebin = to_gpu(
            (
                np.repeat(np.searchsorted([30, 51, 120], last), self.size) * 2
                + meta["edge"]
            ).astype("i8"),
            torch.long,
        )
        assert (
            int(self.cat.min()) >= 0
            and int(self.cat.max()) < NCAT
            and int(self.cell.max()) < NCELL
        )
        self.nx = len(mean) + 10 + proj.shape[1]
        self.x = torch.empty((self.n, self.nx), dtype=torch.float64, device="cuda")
        for sl in slices(self.n):
            self.x[sl] = to_gpu(project(raw[sl], mean, sd, proj))
        rowwt = 1 / np.repeat(self.size * self.q, self.size)
        density = np.r_[
            np.bincount(self.cat.cpu().numpy(), weights=rowwt, minlength=NCAT),
            np.bincount(self.cell.cpu().numpy(), weights=rowwt, minlength=NCELL),
            np.bincount(self.ebin.cpu().numpy(), weights=rowwt, minlength=8),
        ]
        self.scales = to_gpu(np.r_[np.ones(self.nx), np.sqrt(density + 0.001)])
        penalty = np.r_[
            np.full(self.nx, RIDGE),
            np.full(NCAT, 0.002),
            np.full(NCELL, 0.0001),
            np.full(8, 0.0001),
        ]
        self.penalty = to_gpu(penalty) / (self.scales**2)
        self.d = len(self.scales)
        self.obs = meta["status"]
        self.sham = meta["sham"]

    def target(self, arm):
        status = self.sham if arm.startswith("sham") else self.obs
        y = np.array([0.0, 2.0, 0.5, 1.0])[status]
        if arm == "normal":
            y = (status > 0).astype("f8")
        elif arm.endswith("mixed"):
            mixed = np.logical_or.reduceat(
                self.obs == 1, self.off[:-1]
            ) & np.logical_or.reduceat(self.obs == 2, self.off[:-1])
            mask = np.repeat(~mixed, self.size)
            y[mask] = status[mask] > 0
        z = y / np.repeat(np.add.reduceat(y, self.off[:-1]), self.size)
        return to_gpu(z / self.q)

    def linear(self, w):
        theta = w / self.scales
        a = self.nx
        return (
            self.x @ theta[:a]
            + theta[a : a + NCAT][self.cat]
            + theta[a + NCAT : a + NCAT + NCELL][self.cell]
            + theta[-8:][self.ebin]
        )

    def moment(self, d):
        def indices(idx, n):
            return torch.zeros(n, dtype=torch.float64, device="cuda").scatter_add_(
                0, idx, d
            )

        return (
            torch.cat(
                (
                    self.x.T @ d,
                    indices(self.cat, NCAT),
                    indices(self.cell, NCELL),
                    indices(self.ebin, 8),
                )
            )
            / self.scales
        )

    def solve(self, arm, init):
        stamp = time.monotonic()
        target_moment = self.moment(self.target(arm))

        def objective(arg):
            w = to_gpu(arg)
            s = self.linear(w)
            peak = torch.segment_reduce(s, reduce="max", lengths=self.length)
            ex = torch.exp(s - peak[self.group])
            mass = torch.segment_reduce(ex, reduce="sum", lengths=self.length)
            p = ex / (mass[self.group] * self.q)
            loss = (
                (mass.log() + peak).mean()
                - target_moment @ w
                + 0.5 * self.penalty @ (w * w)
            )
            grad = self.moment(p) - target_moment + self.penalty * w
            return float(loss), grad.cpu().numpy()

        result = minimize(
            objective,
            init,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 2400, "maxcor": 25},
        )
        info = {
            "loss": float(result.fun),
            "steps": int(result.nit),
            "gradient_inf": float(abs(result.jac).max()),
            "time_sec": time.monotonic() - stamp,
            "message": str(result.message),
        }
        print(arm, info, flush=True)
        assert info["gradient_inf"] < 1e-6 and np.isfinite(result.x).all(), info
        return result.x, info


def run():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = dict(np.load(WORK / "fit.npz"))
    x = np.load(WORK / "fit-X.npy", mmap_mode="r")
    take = np.sort(DRAW.choice(len(x), min(len(x), 131072), replace=False))
    mean = x[take].mean(axis=0, dtype="f8").astype("f4")
    sd = x[take].std(axis=0, dtype="f8").astype("f4").clip(0.025)
    proj = (DRAW.normal(size=(len(sd), 32)) / np.sqrt(len(sd))).astype("f4")
    source = Source(x, d, mean, sd, proj)
    solution = {}
    report = {}
    init = np.zeros(source.d)
    for arm in ARMS:
        vec, report[arm] = source.solve(
            arm, init if arm == "normal" else solution["normal"]
        )
        solution[arm] = vec
    scale = source.scales.cpu().numpy()
    del source
    theta = np.stack([solution[k] / scale for k in ARMS]).T
    np.savez(
        WORK / "weights.npz", theta=theta, mean=mean, sd=sd, projection=proj, arms=ARMS
    )
    for tag, folder in [("hold", WORK), ("val", VAL)]:
        xx = np.load(folder / f"{tag}-X.npy", mmap_mode="r")
        cat = (
            np.load(WORK / "hold.npz")["cat"]
            if tag == "hold"
            else np.load(VAL / "val-cat.npy")
        )
        dim = len(mean) + 10 + proj.shape[1]
        scores = np.empty((len(xx), len(ARMS)), dtype="f8")
        for sl in slices(len(xx)):
            scores[sl] = (
                project(xx[sl], mean, sd, proj).astype("f8") @ theta[:dim]
                + theta[dim + cat[sl].astype("i4")]
            )
        assert np.isfinite(scores).all()
        np.save(WORK / f"{tag}-scores.npy", scores)
    dump("fit", report)


if __name__ == "__main__":
    run()
