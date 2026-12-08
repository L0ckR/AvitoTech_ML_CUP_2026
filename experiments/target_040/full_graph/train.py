"""Train, resume and evaluate a graph-enhanced listwise ranker from the official release."""
import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
from time import monotonic
from copy import copy

import numpy as np
import polars as pl
import torch

from avito_ranker.model import InputView, Ranker, RankerConfig
from evaluate import write_submission
from experiments.target_039.large_signal_search.retrieved_history_ranker import domain, inputs, muon
from experiments.target_039.large_signal_search.retrieved_history_ranker import train as source
from experiments.target_039.large_signal_search.retrieved_history_ranker.history import compact_block
from .. import raw_shards, validation
from ..aligned_history.train import predict as predict_shard, write_json
from ..donors import DonorIndex, NAMES
from .muon_capture import PlateauMuon

MILESTONES = (16, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 5120)
AVERAGE_LENGTH = 32
HERE = Path(__file__).resolve().parent


def budget(args):
    """Preserve the logical batch while bounding each physical CUDA forward."""
    if args.device == "cpu":
        return min(16, args.microbatch), 2400
    free, _ = torch.cuda.mem_get_info()
    # On WSL2 the CUDA runtime can report a per-process budget while another
    # process occupies the physical card. Query the adapter as well.
    if "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower():
        try:
            mib = subprocess.check_output(
                ["nvidia-smi", "-i", str(torch.cuda.current_device()),
                 "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True, timeout=5)
            free = min(free, int(mib.strip()) * 2**20)
        except (OSError, ValueError, subprocess.SubprocessError):
            free = min(free, 2 * 2**30)
    available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    # Real width-192 backwards on this card reserved 650 MiB at 32 feeds /
    # 3936 candidate slots and 660 MiB at 16 / 4720. Leave room for the
    # larger train shard, optimizer, driver and other consumers of the card.
    for gib, feeds, slots in ((10,96,10000), (7,80,8000), (5,64,7000),
                              (3,48,5200), (1.8,32,3600), (1.1,16,1500)):
        if available >= gib * 2**30:
            return min(args.microbatch,feeds), slots
    return min(args.microbatch,4), 400


def atomic_save(path, state):
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_model(width, seed, device):
    torch.manual_seed(seed)
    names = [*inputs.NAMES, *NAMES]
    view = InputView.from_rows([dict(file=n, scaling="clip_10") for n in names])
    return Ranker(RankerConfig(view=view, d_model=width, n_heads=4)).to(device)


class BoundModel(torch.nn.Module):
    """Supply candidate-aligned graph features to the existing trainer and predictor."""
    def __init__(self, ranker, values):
        super().__init__()
        self.ranker = ranker
        self.values = values
        self.config = ranker.config

    def dense_features(self, batch):
        graph = self.values[batch.candidate_row].float().clamp_(-10, 10)
        graph = graph.masked_fill(~batch.candidate_mask[..., None], 0)
        return self.ranker.dense_features(replace(batch, inputs=torch.cat((batch.inputs, graph), dim=-1)))

    def forward(self, batch, dense, with_position_scores=False):
        return self.ranker(batch, dense, with_position_scores=with_position_scores)


class Data:
    model_factory = staticmethod(make_model)
    exploration = staticmethod(domain.exploration)

    def __init__(self, args):
        self.raw = args.raw
        self.device = args.device
        self.files = {}
        self.banks = {}
        self.donors = DonorIndex(args.donors)
        for split, count in (("train", 512), ("val", 64), ("test", 64)):
            files = sorted((self.raw / split / "impressions").glob("part-*.parquet"))
            if len(files) != count or [int(p.name.split("-")[1]) for p in files] != list(range(count)):
                raise ValueError(f"Incomplete {split}")
            self.files[split] = files
        evaluation = pl.concat([
            pl.scan_parquet(self.files[s]).select("user_id").unique().collect() for s in ("val", "test")
        ]).unique()
        self.excluded = evaluation.filter(pl.col("user_id") > 0)["user_id"].sort().to_numpy()

    def schedule(self, epochs):
        return np.concatenate([np.random.default_rng(8320+i).permutation(len(self.files["train"]))
                               for i in range(epochs)]).tolist()

    def lineage(self):
        return {"graph_sha": self.donors.signature}

    def prepare(self, model, split, part):
        shard = raw_shards.load_shard(self.raw, split, self.files[split][part])
        if split not in self.banks:
            self.banks[split] = raw_shards.vectors(self.raw, split)
        block, lut = compact_block(shard, self.banks[split], self.device)
        values = torch.tensor(self.donors.for_shard(shard), device=self.device)
        return shard, block, lut, BoundModel(model, values)


def normalization(model, data, plan, args):
    total = None
    for part in plan[:8]:
        shard, block, lut, bound = data.prepare(model, "train", part)
        ids = np.flatnonzero(~np.isin(shard.uid, data.excluded))
        measure_args = copy(args)
        measure_args.microbatch = min(budget(args)[0], 16)
        stats = source.moments(bound, shard, block, lut, ids, measure_args)
        total = stats if total is None else tuple(a + b for a,b in zip(total, stats, strict=True))
        del bound, block, lut
    source.apply_statistics(model, *total)


def publish_window(model, args, step, recipe_id):
    # The ring keeps the same float32 shard endpoints that would be available offline.
    slots = args.run / "window"
    slots.mkdir(exist_ok=True)
    atomic_save(slots / f"{step % AVERAGE_LENGTH}.pt",
                dict(step=step, recipe_id=recipe_id, model=model.state_dict()))
    if step not in getattr(args, "milestones", MILESTONES):
        return
    save_mean(args.run, step, recipe_id)


def save_mean(run, step, recipe_id):
    slots = run / "window"
    sums = {}
    count = min(step, AVERAGE_LENGTH)
    for j in range(step - count + 1, step + 1):
        saved = torch.load(slots / f"{j % AVERAGE_LENGTH}.pt", map_location="cpu", weights_only=True)
        if saved["step"] != j or saved["recipe_id"] != recipe_id:
            raise ValueError("SWA window contains the wrong checkpoint")
        for name, tensor in saved["model"].items():
            if name not in sums:
                sums[name] = tensor.double()
            else:
                sums[name].add_(tensor)
    average = {k:(x/count).to(saved["model"][k].dtype) for k,x in sums.items()}
    atomic_save(run / f"mean-{step}.pt", dict(model=average, step=step, window=count, recipe_id=recipe_id))


def load_stats(args, model, step):
    job = args.run / f"mean-{step}.pt"
    saved = torch.load(job, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True)
    return digest(job)


def restore(path, recipe_id, model, opts):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["recipe_id"] != recipe_id:
        raise ValueError("Existing run differs from requested recipe")
    model.load_state_dict(state["model"])
    for opt, values in zip(opts, state["opts"], strict=True):
        opt.zero_grad(set_to_none=True)
        opt.state.clear()
        opt.load_state_dict(values)
    return state["records"], state["steps"]


def forecast(args, model, data, split, step):
    sha = load_stats(args, model, step)
    path = args.run / f"mean-{step}-{split}.parquet"
    receipt = path.with_suffix(".json")
    if receipt.exists() and path.is_file():
        saved = json.loads(receipt.read_text())
        if saved["model_sha256"] == sha and digest(path) == saved["prediction_sha256"]:
            return path
    pieces = []
    for part in range(len(data.files[split])):
        shard, block, lut, bound = data.prepare(model, split, part)
        infer_args = copy(args)
        infer_args.microbatch = budget(args)[0]
        pieces.append(predict_shard(bound, shard, block, lut, infer_args))
        del block, bound, lut
    pred = pl.concat(pieces)
    expected = {"val":1389971, "test":2904806}[split]
    if pred.height != expected or pred.select(pl.struct("feed_id","item_id").n_unique()).item() != expected:
        raise ValueError("Missing or duplicate candidate predictions")
    tmp = path.with_suffix(".tmp")
    if split == "test":
        write_submission(pred, args.raw / "sample_submission.parquet", tmp)
    else:
        pred.write_parquet(tmp)
    tmp.replace(path)
    write_json(receipt, dict(model_sha256=sha, prediction_sha256=digest(path), rows=pred.height))
    return path


def score(args, model, data, step):
    path = forecast(args, model, data, "val", step)
    report = validation.evaluate(args.raw, path, validation.ARCHIVE)
    report.update(model_sha256=digest(args.run / f"mean-{step}.pt"), prediction_sha256=digest(path), step=step)
    write_json(args.run / f"validation-{step}.json", report)
    print("validation", step, {k:round(v["ndcg"], 7) for k,v in report["waves"].items()}, flush=True)


def train(args, data, model, opts):
    plan = data.schedule(args.epochs)
    _, policy_sha = domain.calibration()
    config = dict(seed=args.seed, width=args.width, epochs=args.epochs, microbatch=args.microbatch,
                  plan=plan, policy_sha=policy_sha, **data.lineage(),
                  model=model.config.to_dict(), excluded_users=len(data.excluded),
                  excluded_sha=hashlib.sha256(data.excluded.tobytes()).hexdigest(),
                  optimizer="AdamW+Muon, lr=0.002, WSD", window=AVERAGE_LENGTH)
    if getattr(args, "fixed_slots", None):
        config["fixed_slots"] = args.fixed_slots
    peak_lr = getattr(args,"peak_lr",.002)
    if peak_lr != .002:
        config.update(peak_lr=peak_lr,optimizer=f"AdamW+Muon, lr={peak_lr}, WSD")
    matched = []
    if getattr(args,"match_batches",None):
        origin = json.loads((args.match_batches / "config.json").read_text())
        fields = ("width","seed","epochs","microbatch","fixed_slots","plan","excluded_sha",
                  "warm_start_sha","audience_sha","graph_sha")
        reference_model = config["model"]
        if config.get("relative_activity") and not origin.get("relative_activity"):
            # Only these derived columns differ in the paired input experiment. Every raw tensor is shared.
            cols = [dict(c,rank_and_z=False) if c["file"] in config["relative_activity"] else c
                    for c in reference_model["view"]["inputs"]]
            reference_model = dict(reference_model,view={"inputs":cols})
        if reference_model!=origin["model"] or any(origin.get(k) != config.get(k) for k in fields):
            raise ValueError("Batch reference uses a different source, initialization, or logical training plan")
        source_id = hashlib.sha256(json.dumps(origin,sort_keys=True).encode()).hexdigest()
        previous = torch.load(args.match_batches / "resume.pt",map_location="cpu",weights_only=True)
        matched = previous["records"][:args.match_through]
        if previous["recipe_id"] != source_id or len(matched) != args.match_through or args.stop > len(matched):
            raise ValueError("Reference does not cover the requested paired run")
        del previous
        roster = [{k:r[k] for k in ("step","shard","updates","feeds","rows","physical_budget")} for r in matched]
        config["batch_replay"] = dict(source_recipe=source_id,through=len(roster),
            sha=hashlib.sha256(json.dumps(roster,sort_keys=True).encode()).hexdigest())
        write_json(args.run/"batch-plan.json",dict(source=str(args.match_batches),records=roster))
    recipe_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    path = args.run / "resume.pt"
    steps, records = 0, []
    if path.exists():
        records, steps = restore(path, recipe_id, model, opts)
    else:
        write_json(args.run / "config.json", config)
        normalization(model, data, plan, args)
        if hasattr(data, "initialize"):
            data.initialize(model)
        atomic_save(path, dict(model=model.state_dict(), opts=[o.state_dict() for o in opts],
                               recipe_id=recipe_id, steps=0, records=[]))
    measurement = data.model_factory(args.width, args.seed, args.device)
    captured = None
    if args.cuda_graph_muon and args.device == "cuda":
        captured = PlateauMuon(opts[1],peak_lr)
        opts[1].step = captured.step
    # An interrupted evaluation can always be recovered from its durable named checkpoint.
    milestones = getattr(args, "milestones", MILESTONES)
    for j in milestones:
        if j <= len(records) and not (args.run / f"validation-{j}.json").exists():
            score(args, measurement, data, j)
    for j in range(len(records), min(args.stop, len(plan))):
        start = monotonic()
        shard, block, lut, bound = data.prepare(model, "train", plan[j])
        p = data.exploration(shard)
        keep = np.flatnonzero(~np.isin(shard.uid, data.excluded))
        physical = budget(args)
        if getattr(args, "fixed_slots", None):
            physical = physical[0], min(physical[1],args.fixed_slots)
        if matched:
            if (matched[j]["step"],matched[j]["shard"]) != (j+1,plan[j]):
                raise ValueError("Physical batch roster does not match the next source shard")
            physical = tuple(matched[j]["physical_budget"])
        while True:
            try:
                steps, count, loss = source.learn_shard(bound, opts, steps, j, len(plan), shard, block, lut,
                                                        p, keep, args, physical_budget=physical)
                break
            except torch.cuda.OutOfMemoryError:
                if matched or args.device != "cuda" or physical[0] <= 1:
                    raise
            # Leave the exception scope before releasing intermediate tensors.
            # Prior optimizer steps on this shard must also be rolled back.
            if captured is not None:
                opts[1].step = captured.original
                captured.reset()
                captured = None
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            restored, steps = restore(path, recipe_id, model, opts)
            if len(restored) != j:
                raise ValueError("Could not restore the exact committed shard boundary")
            physical = max(1, physical[0]//2), max(int(shard.size.max()), physical[1]//2)
            print("retrying shard", j+1, "with physical batch", physical, flush=True)
        row = dict(step=j+1, shard=plan[j], updates=steps, feeds=count, rows=int(shard.size[keep].sum()),
                   click_loss=loss, physical_budget=physical, seconds=round(monotonic()-start, 3))
        if matched and any(row[k]!=matched[j][k] for k in ("updates","feeds","rows")):
            raise ValueError("Replayed update count or supervised examples differ from the reference")
        if args.cuda_graph_muon:
            row["captured_muon"] = bool(captured is not None and captured.graph is not None and
                                        opts[1].param_groups[0]["lr"]==peak_lr)
        del block, lut, bound
        records.append(row)
        publish_window(model, args, j+1, recipe_id)
        atomic_save(path, dict(model=model.state_dict(), opts=[o.state_dict() for o in opts],
                               recipe_id=recipe_id, steps=steps, records=records))
        write_json(args.run / "progress.json", dict(shards=j+1, feeds=sum(r["feeds"] for r in records),
                   rows=sum(r["rows"] for r in records), updates=steps, latest=row, recipe_id=recipe_id))
        print(json.dumps(row), flush=True)
        if j+1 in milestones:
            score(args, measurement, data, j+1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "val", "test"))
    p.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--donors", type=Path, default=Path(".cache/target040/donors"))
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--seed", type=int, default=601)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--stop", type=int, default=4096)
    p.add_argument("--step", type=int)
    p.add_argument("--microbatch", type=int, default=96)
    p.add_argument("--cuda-graph-muon",action="store_true",help="Replay the original fixed-rate CUDA optimizer kernels")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.set_defaults(normalization="independent")
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    domain.CACHE = args.donors / "policy"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    lock = (args.run / ("train.lock" if args.action == "train" else f"{args.action}.lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.action != "train":
        config = json.loads((args.run / "config.json").read_text())
        args.width, args.seed = config["width"], config["seed"]
        if args.step is None:
            p.error("Provide the milestone checkpoint to score")
    data = Data(args)
    model = make_model(args.width, args.seed, args.device)
    if args.action == "train":
        train(args, data, model, muon.make_optimizers(model))
    elif args.action == "val":
        score(args, model, data, args.step)
    else:
        print(forecast(args, model, data, "test", args.step))


if __name__ == "__main__":
    main()
