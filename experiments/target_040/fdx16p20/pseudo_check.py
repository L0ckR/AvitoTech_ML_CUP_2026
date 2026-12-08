"""Run the released pseudo-feed constructor and its independent brute-force verifier on real train feeds."""
import importlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .configure import UPSTREAM
from .legacy import bounded_class, legacy_tree


if __name__ == "__main__":
    target = Path(__file__).resolve().with_name("pseudo-feed-check.json")
    legacy_tree()
    root = UPSTREAM / "lab/nn_x/w12/pseudokd"
    sys.path[:0] = [str(root), str(UPSTREAM / "lab/nn_x/w5")]
    native = importlib.import_module("cd_pseudokd")
    data = importlib.import_module("data")
    spec = importlib.util.spec_from_file_location("released_brute_check", root / "tests/pseudo_check.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    torch.set_num_threads(2)
    split = bounded_class(data.SplitData)("train", torch.device("cpu"))
    rng = np.random.default_rng(951)
    chosen = rng.choice(split.n, 512, replace=False)
    generator = torch.Generator().manual_seed(951 + 1100011)
    valid, sources, candidates = 0, 0, 0
    diagnostics = {}
    for ids in split.batches(chosen, cand_budget=8192, max_feeds=64, shuffle=False):
        b = split.gather(ids)
        item_rows = split.c_emb[b["ci"]].long()
        allowed = b["fidx"] % 5 != 0
        pseudo, counters = native.build_pseudo_batch(b, item_rows, allowed, 1., 16, 64, 63, 256, generator)
        sources += len(ids)
        for k, v in counters.items():
            diagnostics[k] = diagnostics.get(k, 0) + int(v)
        if pseudo is None:
            continue
        errors = reference.check_pseudo_batch(b, pseudo, item_rows, allowed, 16, 64, 63)
        if errors:
            raise ValueError(errors[:3])
        mask = pseudo["pseudo_valid"]
        valid += int(mask.sum())
        candidates += int(pseudo["M"][mask].sum())
    assert valid > 0 and sources == 512 and diagnostics["n_blocked"] > 0
    report = dict(train_sources=sources, valid_pseudo_feeds=valid, pseudo_candidates=candidates,
                  source_mask="synthetic blocked subset for checking", counters=diagnostics,
                  brute_force_violations=0)
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
