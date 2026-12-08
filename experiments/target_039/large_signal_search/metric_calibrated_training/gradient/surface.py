"""At frozen steps, compare the change in the assumed noisy ranking with deterministic NDCG."""

import argparse
import ctypes
import json
import subprocess
import numpy as np
from .run import HERE, WORK, kernel, make_baseline, components, FIT_END, TUNE_END, save


def calculate(name):
    d, _, train, _ = make_baseline()
    ff = d["f"]
    a, n = components(ff)
    starts = np.r_[a, len(ff)].astype("i8")
    feeds = ff[a].astype("i4")
    y = np.asarray(d["y"], dtype="u1")
    t = d["t"][a]
    fr = json.loads((HERE / (name + "-frozen.json")).read_text())
    data = np.load(WORK / (name + "-stage.npz"))
    b = data["score"].copy()
    sigma = fr["sigma"]
    g = kernel(b, y, starts, feeds, sigma)[:, 4]
    center = lambda v: v - np.repeat(np.add.reduceat(v, a) / n, n)
    bc = center(b)
    bnorm = np.add.reduceat(bc**2, a)
    outs = np.add.reduceat(g * bc, a)
    specs = {"base": b, "rescale_1_8": b * (1.0 + 1 / 8)}
    summaries = {}
    masks = dict(fit=train[a], cal=d["prior"][a], early=(t > FIT_END) & (t <= TUNE_END), late=t > TUNE_END)
    for arm in ["listnet", "expected_ndcg"]:
        v = center(data[arm].astype("f8"))
        alpha = fr["arms"][arm]["alpha"]
        rho = np.divide(np.add.reduceat(bc * v, a), bnorm, out=np.zeros_like(bnorm), where=bnorm > 1e-20)
        radial = rho * outs
        full = np.add.reduceat(g * v, a)
        tangent = full - radial
        vn = np.add.reduceat(v * v, a)
        radial_ss = rho * rho * bnorm
        for w, tag in [(alpha, "calibrated"), (1 / 8, "small")]:
            specs[arm + "_" + tag] = b + w * v
        summaries[arm] = {
            key: dict(
                directional_derivative=float(full[m].mean()),
                radial_derivative=float(radial[m].mean()),
                tangential_derivative=float(tangent[m].mean()),
                fraction_update_squared_norm_radial=float(np.mean((radial_ss / n)[m]) / np.mean((vn / n)[m])),
            )
            for key, m in masks.items()
        }
    mat = np.ascontiguousarray(np.column_stack(list(specs.values())), dtype="f8")
    out = np.zeros((len(feeds), mat.shape[1]), dtype="f8")
    f = ctypes.CDLL(str(WORK / "surface.so")).surface
    f.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        *([ctypes.c_void_p] * 4),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    f.restype = None
    f(
        len(feeds),
        mat.shape[1],
        starts.ctypes.data,
        feeds.ctypes.data,
        mat.ctypes.data,
        y.ctypes.data,
        sigma,
        128,
        out.ctypes.data,
    )
    smooth = {}
    for key, m in masks.items():
        v = out[m].mean(0)
        smooth[key] = dict(expected_base=float(v[0]), deltas=dict(zip(specs, (v - v[0]).tolist())))
    save(
        HERE / (name + "-surface.json"),
        dict(gaussian_draws=128, frozen_directions=summaries, paired_monte_carlo=smooth),
    )
    print(name, "SURFACE", smooth["early"], smooth["late"], flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("anchor")
    opt = args.parse_args()
    lib = WORK / "surface.so"
    if not lib.exists() or lib.stat().st_mtime_ns < (HERE / "surface.cpp").stat().st_mtime_ns:
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(HERE / "surface.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
    calculate(opt.anchor)
