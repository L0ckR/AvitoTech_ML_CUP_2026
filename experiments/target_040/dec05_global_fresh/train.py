"""Fit the matched click-only and soft-label FDX rankers from identical initialization."""

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker

from ..dec04_native.train import HISTORY, experiment, score_source
from ..dec04_readout import ridge
from ..dec05_e125_packed.panel import json_out
from ..dec05_global_native.launch import free_mib
from ..fdx_pilot.large_subset import compact_subset
from .panel import OUT, SIZE
from .teachers import config, source

SEED = 6731


def main(arm, minimum):
    name = f"exam-{arm}"
    path = OUT / name
    if (
        (path / "source.json").is_file()
        and all((path / f"swa-{s}.npy").is_file() for s in ("val", "test"))
        and (OUT / f"{arm}-fit.json").is_file()
    ):
        return
    ids, prob, panel = source()
    teach = json.loads((OUT / "teachers.json").read_bytes())
    if (
        teach["fidx_sha256"] != panel["source_fidx_sha256"]
        or teach["source_feeds"] != SIZE
        or ridge.digest(OUT / "teacher.npy") != teach["teacher_sha256"]
    ):
        raise ValueError("The soft targets belong to a different source panel")
    previous = [
        OUT.parent / "dec05_global_native/results.json",
        OUT.parent / "dec05_student_trajectory/five-epochs/exam-replica/source.json",
        OUT.parent / "dec05_student_seeds/five-epochs/exam-replica/source.json",
        OUT.parent / "dec05_student_expand/expanded-six-teachers/results.json",
    ]
    completed = {str(p): p.is_file() and p.stat().st_size > 0 for p in previous}
    print("Preceding artifact check", completed, flush=True)
    while (free := free_mib()) < minimum:
        print("Waiting for primary GPU slot", free, "MiB free", flush=True)
        time.sleep(40)
    cap = min(14 * 1024, free - 1024) * 2**20
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, cap / torch.cuda.get_device_properties(0).total_memory)
    )
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    recipe, cfg = config()
    torch.manual_seed(SEED)
    initial = Ranker(cfg)
    h = hashlib.sha256()
    for k, x in initial.state_dict().items():
        h.update(k.encode())
        h.update(x.numpy().tobytes())
    del initial
    dev = torch.device("cuda")
    start = time.monotonic()
    if (path / "source.pt").exists():
        # A prospective score-only retry can release the compact source before loading test.
        st = torch.load(path / "source.pt", map_location="cpu", weights_only=True)
        rec = st["record"]
        if (
            rec["source_seed"] != SEED
            or rec["selected_fidx_sha256"] != panel["source_fidx_sha256"]
            or rec["epochs"] != 5
            or (arm == "student") != ("teachers" in rec)
        ):
            raise ValueError("Incompatible checkpoint on retry")
        model = Ranker(cfg).to(dev)
        model.load_state_dict(st["model"])
        score_source(name, path, model, cfg, rec, dev, cfg.view)
    else:
        meta = read_feeds("train")
        data = compact_subset(meta, ids, cfg.view, dev, HISTORY, scattered=True)
        if data.n_candidates != teach["source_candidates"]:
            raise ValueError("Soft-label candidate row mismatch")
        soft = None
        record = None
        domain = None
        if arm == "student":
            soft = torch.from_numpy(np.load(OUT / "teacher.npy")).to(dev)
            record = teach
            domain = "random"
        spec = {
            "roster": ids,
            "adapted": np.arange(len(ids)),
            "prob": prob,
            "policy_fit_roster": 630241,
        }
        experiment(
            name,
            data,
            meta,
            spec,
            cfg.view,
            cfg,
            recipe,
            5,
            dev,
            SEED,
            OUT,
            cfg.view,
            soft=soft,
            teacher_record=record,
            expected_source_feeds=SIZE,
            distillation_domain=domain,
        )
    rec = json.loads((path / "source.json").read_bytes())
    json_out(
        OUT / f"{arm}-fit.json",
        {
            "arm": arm,
            "preceding_results": completed,
            "source_sha256": panel["source_fidx_sha256"],
            "initial_sha256": h.hexdigest(),
            "source_json_sha256": ridge.digest(path / "source.json"),
            "allocator_cap": cap,
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "starting_free_mib": free,
            "seconds": time.monotonic() - start,
            "variants": rec["variants"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["control", "student"])
    p.add_argument("--free-mib", type=int, default=9216)
    a = p.parse_args()
    main(a.arm, a.free_mib)
