"""Inject matched f4 snapshots into history tokens and update all weights."""

import argparse
from fcntl import LOCK_EX, flock
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch
from torch import nn

from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.history_f4_clock.clock_data import CLOCK, MANIFEST, former_values, old_item_values
from experiments.target_039.terminal_mask.measure import ANCHOR, FEATURES, VAL, batches_for, evaluate, fit, load_data, score
from experiments.target_039.temporal_f4.production_probe import nonlinear_f4
from neural_data import collate_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END

SEEDS = (666, 42)
HISTORY = 128
BATCH = 64
ARMS = ("stale", "transport")
CLOCK_STEPS = 80
FIT_FEEDS = 7533
HOLD_FEEDS = 6880
WORK_DIR = Path("/tmp/avito-history-f4-neural")


class ProfiledRanker(HistoryRanker):
    def __init__(self, **params):
        super().__init__(**params)
        self.clock_projection = nn.Linear(3, params["width"], bias=False)
        nn.init.zeros_(self.clock_projection.weight)

    def forward(self, batch):
        extra = self.clock_projection(batch["history_clock"])
        extra = extra.masked_fill(batch["history_padding"][..., None], 0.)
        length = extra.shape[1]

        def include_history(_module, args):
            tokens, = args
            updated_history = tokens[:, 1:1+length] + extra
            return (torch.cat((tokens[:, :1], updated_history, tokens[:, 1+length:]), dim=1),)

        with self.input_norm.register_forward_pre_hook(include_history):
            return super().forward(batch)


class ClockView:
    def __init__(self, dataset, values):
        self.dataset = dataset
        self.values = torch.from_numpy(values)

    def __getattr__(self, key):
        return getattr(self.dataset, key)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        item["history_clock"] = self.values[self.history_offsets[idx]:self.history_offsets[idx+1]]
        return item


def features():
    paths = sorted((VAL / "impressions").glob("*.parquet"))
    meta = pl.read_parquet(paths, columns=["feed_id", "timestamp", "item_id", "history__item_id"]).sort("timestamp", "feed_id")
    candidates = meta["item_id"].list.explode().to_numpy()
    manifest = json.loads(MANIFEST.read_text())
    if len(manifest) != 62:
        raise ValueError("Expected all 62 verified production shards")
    previous = old_item_values((None, candidates), [Path(o["path"]) for _,o in sorted(manifest.items())])
    history = meta["history__item_id"].list.head(HISTORY)
    widths = history.list.len().to_numpy().astype(np.int64)
    keys = history.filter(pl.Series(widths > 0)).list.explode().to_numpy()
    times = np.repeat(meta["timestamp"].to_numpy(), widths)
    f4, past, known = former_values(previous, keys)
    elapsed = (times[known] - past[known])/86400.
    if not np.all((elapsed > 0) & (elapsed <= CLOCK_STEPS / 4)):
        raise ValueError("History measurements must be earlier and within the clock's fixed 20-day horizon")
    clock = json.loads(CLOCK.read_text())
    new = nonlinear_f4(f4[known], elapsed, clock, steps=CLOCK_STEPS)
    np.testing.assert_array_equal(
        new[:32], nonlinear_f4(f4[known][:32], elapsed[:32], clock, steps=CLOCK_STEPS),
    )
    stale = np.zeros((len(keys),3), dtype=np.float32)
    stale[known] = np.column_stack((2 * f4[known] - 1., np.log1p(elapsed), np.ones(len(elapsed))))
    transport = stale.copy()
    transport[known,0] = 2 * new - 1.
    return meta["feed_id"].to_numpy(), widths, {"stale":stale,"transport":transport}, {
        "history_slots_with_projection":int(known.sum()),"history_slots":len(keys),
        "projection_mean_abs_change":float(np.abs(new-f4[known]).mean()),"earlier_items":len(previous),
        "clock_sha256":digest(CLOCK), "clock_steps":CLOCK_STEPS, "manifest_sha256":digest(MANIFEST),
    }


def load_seed(seed):
    source = ANCHOR.parent.parent / f"seed-{seed}" / "pretrained.pt"
    archive = torch.load(source, map_location="cpu", weights_only=True)
    if archive["epoch"] != 0:
        raise ValueError("Expected stage-zero production weights")
    archive["model_params"]["history_limit"] = HISTORY
    archive["state_dict"]["position.weight"] = archive["state_dict"]["position.weight"][:HISTORY]
    return load_data(VAL, FEATURES, archive), archive


def expected_receipt(seed, arm):
    source = ANCHOR.parent.parent / f"seed-{seed}" / "pretrained.pt"
    return {"seed":seed, "arm":arm, "source_sha256":digest(source),
            "runner_sha256":digest(Path(__file__)), "clock_sha256":digest(CLOCK),
            "manifest_sha256":digest(MANIFEST), "history_limit":HISTORY, "batch_size":BATCH}


def read_finished(directory, seed, arm):
    path = directory / f"{arm}.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    parquet = directory / f"{arm}.parquet"
    if (any(record.get(key) != value for key, value in expected_receipt(seed, arm).items())
            or not parquet.is_file() or digest(parquet) != record["prediction_sha256"]):
        raise ValueError(f"Stale or incomplete prediction cache at {path}; use a different work directory")
    return record


def write_json(path, data):
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def train_seed(seed, work_dir):
    directory = work_dir / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        remaining = [arm for arm in ARMS if read_finished(directory, seed, arm) is None]
        if not remaining:
            return
        feed_ids, widths, clocks, support = features()
        print(json.dumps({"seed":seed,"support":support}),flush=True)
        actual, archive = load_seed(seed)
        np.testing.assert_array_equal(actual.feeds["feed_id"].to_numpy(), feed_ids)
        np.testing.assert_array_equal(np.diff(actual.history_offsets), widths)
        times = actual.feeds["timestamp"].to_numpy()
        users = actual.feeds["user_id"].to_numpy()
        old, hold = np.flatnonzero(times <= FIT_END), np.flatnonzero(times > FIT_END)
        eligible = old[(users[old] <= 0) | ~np.isin(users[old], users[hold])]
        if (len(eligible), len(hold)) != (FIT_FEEDS, HOLD_FEEDS):
            raise ValueError("Randomized selection changed")
        plan = batches_for(actual, eligible, BATCH, seed)
        params = archive["model_params"]
        baseline = HistoryRanker(**params)
        baseline.load_state_dict(archive["state_dict"])
        baseline.eval()
        batch = collate_feeds([actual[int(ix)] for ix in eligible[:8]])
        with torch.inference_mode():
            reference = baseline(batch)
        for arm in remaining:
            start = time.monotonic()
            torch.manual_seed(seed)
            candidate = ProfiledRanker(**params)
            receipt = candidate.load_state_dict(archive["state_dict"], strict=False)
            if receipt.missing_keys != ["clock_projection.weight"] or receipt.unexpected_keys:
                raise ValueError("The expected clock projection is the only missing weight")
            candidate.eval()
            view = ClockView(actual, clocks[arm])
            with torch.inference_mode():
                probe = collate_feeds([view[int(ix)] for ix in eligible[:8]])
                torch.testing.assert_close(candidate(probe), reference, rtol=0, atol=0)
            receipt = fit(candidate, view, plan, None, None, stage=1)
            trained = candidate.clock_projection.weight.norm().item()
            if trained <= 1e-6:
                raise ValueError("The new clock projection did not update")
            key = "encoder.layers.0.self_attn.in_proj_weight"
            if torch.equal(candidate.state_dict()[key], archive["state_dict"][key]):
                raise ValueError("The existing encoder did not update")
            frame = score(candidate, view, hold, BATCH)
            parquet = directory / f"{arm}.parquet"
            temporary = parquet.with_suffix(".parquet.partial")
            frame.write_parquet(temporary)
            temporary.replace(parquet)
            record = {**expected_receipt(seed, arm), **receipt, "support":support,
                      "clock_weight_l2":trained, "prediction_sha256":digest(parquet),
                      "prediction_rows":len(frame), "elapsed_seconds":time.monotonic()-start}
            write_json(directory / f"{arm}.json", record)
            print(json.dumps(record),flush=True)


def collect(work_dir):
    predicted, records = {}, {}
    for seed in SEEDS:
        directory = work_dir / f"seed-{seed}"
        records[seed] = {}
        for arm in ARMS:
            receipt = read_finished(directory, seed, arm)
            if receipt is None:
                raise ValueError(f"Missing completed predictions for seed {seed}, arm {arm}")
            frame = pl.read_parquet(directory / f"{arm}.parquet")
            if len(frame) != receipt["prediction_rows"] or receipt["actual_steps"] != (FIT_FEEDS + BATCH - 1) // BATCH:
                raise ValueError("Prediction count or update budget changed")
            predicted[f"{arm}_{seed}"] = frame
            records[seed][arm] = receipt
    support = records[SEEDS[0]][ARMS[0]]["support"]
    if any(record["support"] != support for pair in records.values() for record in pair.values()):
        raise ValueError("Feature support differs across completed arms")
    for arm in ARMS:
        first, second = tuple(predicted[f"{arm}_{seed}"] for seed in SEEDS)
        keys = first.select("feed_id","item_id","target")
        if not keys.equals(second.select("feed_id","item_id","target")):
            raise ValueError("Seeds differ on evaluated keys and labels")
        f, i = (first[k].to_numpy() for k in ("feed_id","item_id"))
        stacked = np.stack([ordinal(f,i,frame["score"].to_numpy()) for frame in (first,second)])
        predicted[arm] = keys.with_columns(pl.Series("score",stacked.mean(axis=0)))
    contrasts = [("transport","stale"),("transport","r02"),
                 ("preserve_sid_transport","preserve_sid_stale"),
                 ("preserve_sid_transport","sid"),("preserve_sid_stale","sid")]
    contrasts.extend((f"transport_{s}",f"stale_{s}") for s in SEEDS)
    actual, _ = load_seed(SEEDS[0])
    return {"history_limit":HISTORY,"fit_feeds":FIT_FEEDS,"batch_size":BATCH,"support":support,
            "training":records,"validation":evaluate(actual,predicted,contrasts)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--seed",type=int,choices=SEEDS)
    operation.add_argument("--output",type=Path)
    parser.add_argument("--work-dir",type=Path,default=WORK_DIR)
    parser.add_argument("--threads",type=int,default=5)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.seed is not None:
        train_seed(args.seed, args.work_dir)
    else:
        write_json(args.output, collect(args.work_dir))
