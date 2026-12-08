"""Score only the held source feeds, using the official inference domain for every member."""

import gc
import hashlib
import json
from time import monotonic, sleep
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.training.predict import predict
from ..dec04_native.train import HISTORY, CAP, MAX_FEEDS
from ..dec04_bounded_features.covis_inputs import attach
from ..fdx_pilot.large_subset import compact_subset
from .roster import MODELS, OUT


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resource():
    free = torch.cuda.mem_get_info()[0]
    while free < 8 * (1 << 30):
        print(
            "Waiting for at least 8 GiB GPU headroom",
            round(free / (1 << 30), 2),
            flush=True,
        )
        sleep(10)
        free = torch.cuda.mem_get_info()[0]
    return round(free / (1 << 30), 3)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    resource()
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    z = np.load(OUT / "roster.npz")
    ids = z["fidx"]
    meta = read_feeds("train")
    simple = torch.load(
        MODELS["native_early"][0] / "early.pt", map_location="cpu", weights_only=True
    )
    base = RankerConfig.from_dict(simple["config"]).view
    assert len(base.columns) == 20 and all(
        c.file.startswith("ctx_") for c in base.columns
    )
    data = compact_subset(
        meta, ids, base, torch.device("cuda"), HISTORY, scattered=True
    )
    assert data.domain_mix is None and np.array_equal(
        data.feed_sizes, meta["M"].to_numpy()[ids]
    )
    report = dict(
        feeds=len(ids),
        rows=data.n_candidates,
        domain="same frozen inference domain as val/test, unobserved positions",
        members={},
    )
    attached = False
    for name, (folder, tag) in MODELS.items():
        headroom = resource()
        file = folder / f"{tag}.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)
        cfg = RankerConfig.from_dict(state["config"])
        is_rich = any(c.file.startswith("bounded_cv_") for c in cfg.view.columns)
        if is_rich and not attached:
            attach("train", data, base, ids)
            attached = True
        assert data.view == cfg.view
        model = Ranker(cfg).to("cuda")
        model.load_state_dict(state["model"])
        p = predict(model, data, max_candidates=CAP, max_feeds=MAX_FEEDS, tf32=True)
        assert p.shape == (data.n_candidates,) and np.isfinite(p).all()
        np.save(OUT / f"{name}-source.npy", p)
        report["members"][name] = dict(
            sha256=digest(file),
            file=str(file),
            columns=cfg.view.n_inputs,
            headroom_before_gib=headroom,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(name, round(monotonic() - start, 1), flush=True)
    report["peak_allocated_gib"] = round(
        torch.cuda.max_memory_allocated() / (1 << 30), 3
    )
    report["elapsed_seconds"] = round(monotonic() - start, 1)
    (OUT / "inference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
