"""Average parameters from each owned trajectory, then predict the complete original menus."""
import argparse
import copy
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl
import torch

from . import collect, stream
from .. import evaluate as ev, seed_pool, train
from ..collab_input import continue_graph as graph


def parameters(seed, end):
    base, _ = graph.load_source_graph(seed, 128, "cpu")
    if end in stream.ENDS:
        path = stream.bundle(seed, end)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["index"] != end or state["recipe"]["seed"] != seed or
                state["recipe"]["model_config"] != base.config.to_dict() or
                len(state["sources"]) != stream.WIDTH):
            raise ValueError(f"Incomplete window {seed}/{end}")
        base.load_state_dict(state["last"], strict=True)
        averaged = copy.deepcopy(base)
        averaged.load_state_dict(state["mean"], strict=True)
        return base.eval(), averaged.eval(), state["sources"]
    start, end = next(window for window in collect.WINDOWS if window[1] == end)
    named = set(dict(base.named_parameters()))
    plan = graph.schedule()
    sums, buffers, sources = {}, {}, []
    previous = 0
    for index in range(start, end + 1):
        path = collect.frame(seed, index)
        state = torch.load(path, map_location="cpu", weights_only=True)
        recipe = state["recipe"]
        if (recipe["seed"] != seed or state["index"] != index or recipe["model_config"] != base.config.to_dict()
                or state["last"]["part"] != plan[index - 1] or state["steps"] <= previous):
            raise ValueError("The source trajectory changed")
        previous = state["steps"]
        for key, tensor in state["model"].items():
            if key in named:
                if key not in sums:
                    sums[key] = tensor.double()
                else:
                    sums[key].add_(tensor)
            elif key not in buffers:
                buffers[key] = tensor
            elif not torch.equal(buffers[key], tensor):
                raise ValueError(f"Nonconstant model buffer {key}")
        sources.append(ev.sha(path))
    base.load_state_dict(state["model"], strict=True)
    averaged = copy.deepcopy(base)
    weights = dict(buffers)
    for key in named:
        weights[key] = (sums[key] / len(sources)).to(state["model"][key].dtype)
    averaged.load_state_dict(weights, strict=True)
    return base.eval(), averaged.eval(), sources


@torch.inference_mode()
def predict_shard(split, part, models, bank, rng):
    first = next(iter(models.values()))
    shard, block, lut = train.prepare(split, part, bank, "cpu")
    make_batch = graph.converter_for(shard)
    out = {name: np.full(len(shard.iid), np.nan, dtype="f4") for name in models}
    for ids in train.batches(shard, np.arange(len(shard)), 64, rng, False):
        batch = make_batch(block, ids, lut)
        rows = batch.candidate_row[batch.candidate_mask].numpy()
        dense = first.dense_features(batch)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for name, model in models.items():
                values = model(batch, dense)
                out[name][rows] = values[batch.candidate_mask].float().numpy()
    if not all(np.isfinite(scores).all() for scores in out.values()):
        raise ValueError(f"Missing candidate forecast in {split}/{part}")
    return pl.DataFrame(dict(feed_id=np.repeat(shard.feed, shard.size), item_id=shard.iid, **out))


def forecast_path(split, end):
    return collect.WORK / f"{end}-{split}.parquet"


def forecast(split, end, release_kind=None):
    path = forecast_path(split, end)
    endpoint = split == "test" and release_kind is not None and release_kind.startswith("last")
    kind = release_kind.removeprefix("last") if endpoint else release_kind
    if endpoint:
        path = path.with_name(f"{end}-test-{release_kind}.parquet")
    receipt = path.with_suffix(".json")
    models, origins = {}, {}
    for seed in collect.SEEDS:
        if split == "test" and kind in ("42", "666") and str(seed) != kind:
            continue
        last, mean, origins[str(seed)] = parameters(seed, end)
        if split == "val" or endpoint:
            models[f"last{seed}"] = last
        if not endpoint:
            models[f"mean{seed}"] = mean
    config = dict(window_end=end, split=split, sources=origins, models=list(models),
                  device="cpu", dtype="bf16", threads=torch.get_num_threads(), microbatch=64)
    if path.exists() and receipt.exists():
        if json.loads(receipt.read_text()) != dict(config=config, sha256=ev.sha(path)):
            raise ValueError("Stored predictions differ from the requested model, device or candidate set")
        return path
    views = [m.config.view.to_dict() if hasattr(m.config.view, "to_dict") else m.config.to_dict()
             for m in models.values()]
    if any(v != views[0] for v in views[1:]):
        raise ValueError("Cannot share raw features for different network input layouts")
    rng = np.random.default_rng(99)
    bank = train.get_bank(split, "mmap", "cpu")
    frames = [predict_shard(split, int(part), models, bank, rng) for part in train.parts(split)]
    table = pl.concat(frames).sort(ev.KEY)
    keys, _ = seed_pool.canonical(split)
    if not table.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Prediction keys differ from the official menus")
    with NamedTemporaryFile(dir=collect.WORK, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        table.write_parquet(temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    ev.write_report(receipt, dict(config=config, sha256=ev.sha(path)))
    return path


def parity():
    from ..collab_input.release_comparison import cpu_release
    model, sha = graph.load_source_graph(42, 128, "cpu")
    raw = cpu_release.checked_forecast("val", sha)[0]
    sample = predict_shard("val", 0, {"score": model}, train.get_bank("val", "mmap", "cpu"), np.random.default_rng(99))
    keys = sample.select(ev.KEY)
    expected = pl.read_parquet(raw).join(keys, on=ev.KEY, how="semi").sort(ev.KEY)
    actual = sample.sort(ev.KEY)
    if not expected.select(ev.KEY).equals(actual.select(ev.KEY)):
        raise ValueError("Bad CPU check keys")
    np.testing.assert_array_equal(actual["score"].to_numpy(), expected["score"].to_numpy())
    print("CPU parity", len(actual), "identical source scores", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parity", action="store_true")
    cli.add_argument("--end", type=int, choices=(200, 256, *stream.ENDS), default=200)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    if args.parity:
        parity()
    else:
        print(forecast("val", args.end), flush=True)
