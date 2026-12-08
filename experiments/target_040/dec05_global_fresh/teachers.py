"""Score only new global buyers with four frozen teachers in the random-display domain."""

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training.train import TrainingRecipe

from ..dec04_neural.archive_model import ArchiveRanker
from ..dec04_readout import ridge
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_e125.scaled_train import release
from ..dec05_global_e125.train import select_device
from ..dec05_global_native.panel import ARMS, E125, FDX
from ..dec05_teacher_gate.student import memory_batch
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array
from .panel import OUT, SIZE

CHUNK = 8192


def config():
    recipe = TrainingRecipe.read(recipe_dir() / "student_wide.toml")
    view = InputView(
        tuple(c for c in recipe.model.view.columns if c.file.startswith("ctx_"))
    )
    if len(view.columns) != 20:
        raise ValueError("Unexpected FDX feature view")
    return recipe, replace(recipe.model, view=view, d_model=192)


def source():
    record = json.loads((OUT / "panel.json").read_bytes())
    ids = np.load(OUT / "source-fidx.npy")
    prob = np.load(OUT / "source-prob.npy")
    if (
        len(ids) != SIZE
        or digest(ids) != record["source_fidx_sha256"]
        or digest(prob) != record["source_prob_sha256"]
    ):
        raise ValueError("Fresh draw changed")
    return ids, prob, record


def ensemble(ckpts, dev, cfg):
    models = {}
    for name, p in ckpts.items():
        state = torch.load(p, map_location="cpu", weights_only=True)
        if name.startswith("fdx"):
            model = Ranker(cfg)
            if state["record"]["arm"] != f"exam-{name[4:]}" or state["record"][
                "columns"
            ] != [x.file for x in cfg.view.columns]:
                raise ValueError("Global FDX checkpoint metadata differs")
            state = state["model"]
        else:
            model = ArchiveRanker()
        model.load_state_dict(state)
        models[name] = model.to(dev).eval()
    return models


def predict(data, indices, models, device):
    n = data.feed_sizes[indices]
    off = int(data.candidate_offsets[indices[0]])
    raw = {name: np.full(n.sum(), np.nan, dtype="f4") for name in models}
    with torch.inference_mode():
        for group in data.plan_batches(indices, 2048, 24):
            b = data.gather(group)
            rows = b.candidate_row[b.candidate_mask].numpy() - off
            b.target = None
            if b.domain_mix is not None or b.position is not None:
                raise ValueError(
                    "Teacher saw a logged-domain or displayed-position input"
                )
            b = memory_batch(b, device)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                for name, model in models.items():
                    raw[name][rows] = model(b)[b.candidate_mask].float().cpu().numpy()
    if any(not np.isfinite(x).all() for x in raw.values()):
        raise ValueError("Missing soft target rows")
    return raw


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    ids, _, panel = source()
    done = OUT / "teachers.json"
    if done.exists():
        r = json.loads(done.read_bytes())
        if (
            r["fidx_sha256"] != digest(ids)
            or ridge.digest(OUT / "teacher.npy") != r["teacher_sha256"]
        ):
            raise ValueError("Cached soft targets changed")
        return
    _, cfg = config()
    meta = read_feeds("train")
    data = compact_subset(meta, ids, cfg.view, torch.device("cpu"), 256, scattered=True)
    if data.n_candidates != panel["source_candidates"] or data.domain_mix is not None:
        raise ValueError("Unexpected source")
    ckpts = {
        **{f"fdx_{a}": FDX / f"exam-{a}/swa.pt" for a in ARMS},
        **{f"e125_{a}": E125 / f"scaled-98304-e4/{a}/epoch4.pt" for a in ARMS},
    }
    while not all(p.is_file() for p in ckpts.values()):
        time.sleep(10)
    hashes = {name: ridge.digest(p) for name, p in ckpts.items()}
    blocks = []
    dev, free = select_device()
    models = ensemble(ckpts, dev, cfg)
    out = OUT / "teacher-chunks"
    out.mkdir(exist_ok=True)
    for start in range(0, SIZE, CHUNK):
        index = np.arange(start, min(start + CHUNK, SIZE))
        receipt = out / f"{start}.json"
        chunks = {k: out / f"{start}-{k}.npy" for k in models}
        if receipt.is_file():
            last = json.loads(receipt.read_bytes())
            if (
                last["models"] != hashes
                or last["fidx"] != digest(ids[index])
                or any(
                    ridge.digest(chunks[k]) != v for k, v in last["pred_sha256"].items()
                )
            ):
                raise ValueError("Cached teacher shard differs")
        else:
            try:
                raw = predict(data, index, models, dev)
            except torch.cuda.OutOfMemoryError:
                raw = None
            if raw is None:
                del models
                release()
                dev = torch.device("cpu")
                models = ensemble(ckpts, dev, cfg)
                raw = predict(data, index, models, dev)
            for k, x in raw.items():
                write_array(chunks[k], x)
            n = data.feed_sizes[index]
            json_out(
                receipt,
                {
                    "models": hashes,
                    "fidx": digest(ids[index]),
                    "source_rows": int(n.sum()),
                    "device": str(dev),
                    "initial_free_bytes": free,
                    "pred_sha256": {k: ridge.digest(p) for k, p in chunks.items()},
                },
            )
            print("Soft target feeds", index[-1] + 1, "of", SIZE, dev, flush=True)
        blocks.append(
            sum(
                ridge.zscore(np.load(p), data.feed_sizes[index])
                for p in chunks.values()
            )
            / len(chunks)
        )
    total = np.concatenate(blocks).astype("f4")
    if total.shape != (data.n_candidates,) or not np.isfinite(total).all():
        raise ValueError("Incomplete soft targets")
    write_array(OUT / "teacher.npy", total)
    rec = {
        "fidx_sha256": digest(ids),
        "source_feeds": len(ids),
        "source_candidates": len(total),
        "known_buyer_overlap_old_eval": 0,
        "recipe": "Random domain; equal average of within-feed standardized logits from four frozen models with temperature 1.",
        "members": hashes,
        "panel_sha256": ridge.digest(OUT / "panel.json"),
        "teacher_sha256": ridge.digest(OUT / "teacher.npy"),
    }
    json_out(done, rec)
    json_out(Path(__file__).with_name("teachers.json"), rec)


if __name__ == "__main__":
    main()
