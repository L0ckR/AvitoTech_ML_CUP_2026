"""Prepare only immutable train-trained forecasts in canonical flat candidate order."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from ..dec04_ensemble.mixer import layout
from ..dec04_readout import ridge
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array

ROOT = ridge.HOST / "dec05_source_meta"
NATIVE = ridge.HOST / "dec04_native"
NN = ridge.CACHE / "dec04_neural"
TRAJ = ridge.HOST / "dec05_native_trajectory"
RICH = NATIVE / "panel-density160/covis"
CHECKPOINTS = (
    ("rich", "density_swa", RICH / "exam-adapted", "swa"),
    ("rich", "uniform_swa", RICH / "exam-uniform", "swa"),
    ("context", "context_swa", NATIVE / "exam-adapted", "swa"),
    ("context", "context_covis_warm", NATIVE / "warm-covis", "covis"),
    ("e125", "e125_epoch2", NN / "e125-checkpoints", "source"),
    ("e125", "e125_density_covis", NN / "e125-density/density-covis", "source"),
    ("content", "content", NN / "content", "source"),
    ("trajectory", "native_trajectory", TRAJ, "trajectory"),
    ("trajectory", "native_no_input", TRAJ, "control"),
)
SAS_HASH = {
    "val": "4fd7d7e39029ff0ee3b049c5d714cc37e71e85c2752b36767884ec75a5e5e009",
    "test": "93ed11322493458f2ef692a9bf8047cf15b7d49a218a35e15c31f07a68e00b0d",
}
SAS = ("next_feed_new", "next_new", "hmax32")


def directory(student):
    return ROOT / ("with-student" if student else "first")


def frozen_geometry(split):
    dest = ROOT / "sasrec-epoch3"
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"{split}-low.npy"
    if not target.is_file():
        with TemporaryDirectory(dir=dest) as folder:
            snapshot = Path(folder) / target.name
            copyfile(NN / "sequence" / target.name, snapshot)
            if ridge.digest(snapshot) != SAS_HASH[split]:
                raise ValueError(
                    f"{split} geometry differs from the frozen SASRec epoch-three export"
                )
            snapshot.replace(target)
    if ridge.digest(target) != SAS_HASH[split]:
        raise ValueError(f"Corrupted frozen SASRec geometry for {split}")
    return target


def main(student=False):
    out = directory(student)
    out.mkdir(exist_ok=True, parents=True)
    paths = list(CHECKPOINTS)
    if student:
        paths.append(
            ("student", "native_student", NATIVE / "distilled/exam-student", "swa")
        )
    members = [(family, name) for family, name, _, _ in paths] + [
        ("sasrec", name) for name in SAS
    ]
    families = np.array([k for k, _ in members])
    unique = np.unique(families)
    prior = np.array(
        [1 / (len(unique) * (families == k).sum()) for k in families], dtype="f8"
    )
    meta = {
        "members": members,
        "family_prior": prior.tolist(),
        "members_sha": {},
        "splits": {},
    }
    for split in ("val", "test"):
        f, _, n, g = layout(split)
        sasfile = frozen_geometry(split)
        low = np.load(sasfile, mmap_mode="r")
        names = json.loads((NN / "sequence/exports.json").read_text())["low"]
        rows = int(n.sum())
        z = np.empty((rows, len(members)), "f4")
        for i, (_, name, folder, tag) in enumerate(paths):
            p = folder / f"{tag}-{split}.npy"
            score = np.load(p, mmap_mode="r")
            if score.shape != (rows,) or not np.isfinite(score).all():
                raise ValueError(f"Invalid source {p}")
            meta["members_sha"].setdefault(name, {})[split] = ridge.digest(p)
            z[:, i] = ridge.zscore(score, n)
        for i, name in enumerate(SAS, len(paths)):
            z[:, i] = ridge.zscore(low[:, names.index(name)], n)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite member z-score")
        base = z @ prior.astype("f4")
        rank = blend.midrank(-base, g)
        # Source-only candidate disagreement, its concentration near the first ten positions,
        # and slate-level variation in the reliability of the family's history.
        feat = np.empty((rows, 4 * z.shape[1]), "f4")
        d = z - base[:, None]
        m = z.shape[1]
        feat[:, :m] = d
        feat[:, m : 2 * m] = d * np.exp(-(rank[:, None] - 1.0) / 10.0)
        feat[:, 2 * m : 3 * m] = d * np.tanh((np.log1p(n[g, None]) - 4.0) / 1.5)
        feat[:, 3 * m : 4 * m] = d * np.tanh(
            (np.log1p(np.minimum(f["H"].to_numpy(), 256))[g, None] - 3.0) / 2.0
        )
        write_array(out / f"{split}-z.npy", z)
        write_array(out / f"{split}-x.npy", feat)
        write_array(out / f"{split}-equal.npy", base)
        meta["splits"][split] = {
            "rows": rows,
            "feeds": len(n),
            "source_geometry_sha": SAS_HASH[split],
        }
        print(split, len(n), rows, len(members), flush=True)
    (out / "roster.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--student", action="store_true")
    main(p.parse_args().student)
