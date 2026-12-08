"""Run the frozen paired H2 fine-tuning study after the main campaign completes."""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
for parent in Path(__file__).resolve().parents:
    if (parent / "neural_model.py").exists():
        sys.path.insert(0, str(parent))
        break

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Subset

from evaluate import ranking_metrics, write_submission
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END, TUNE_END, predictions
from history_status import HistoryOverlay, StatusHistoryRanker, build_lookup, sha256


HERE = Path(__file__).resolve().parent
SEEDS = (666, 42)
ARMS = ("control", "status_recovery")


def save_json(path, value):
    temporary = Path(path).with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_hash(device):
    digest = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    if device == "cuda":
        digest.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
    return digest.hexdigest()


def train_epoch(model, batches, optimizer, device):
    model.train()
    order = hashlib.sha256()
    total, feeds, steps = 0.0, 0, 0
    for batch in batches:
        order.update(batch.pop("_feed_id").numpy().tobytes())
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch).float()
        loss = ranking_loss(logits, batch["target"], batch["candidate_padding"], kind="listnet")
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite H2 training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach()) * len(logits)
        feeds += len(logits)
        steps += 1
    return {"loss": total / feeds, "feeds": feeds, "steps": steps, "feed_order_sha256": order.hexdigest()}


def measure(frame):
    return ranking_metrics(frame["feed_id"], frame["target"], frame["score"])


def run_arm(arm, seed, initial, val, test, indices, output, template, device):
    output.mkdir()
    model = StatusHistoryRanker(**initial["model_params"]) if arm == "status_recovery" else HistoryRanker(**initial["model_params"])
    if arm == "status_recovery":
        model.load_initial(initial["state_dict"])
    else:
        model.load_state_dict(initial["state_dict"])
    model.to(device)
    # Reset after every constructor/loading step; extra parameters cannot shift dropout RNG.
    seed_training(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-5)
    batches = DataLoader(Subset(val, list(map(int, indices["fit"]))), batch_size=64, shuffle=True,
                         generator=torch.Generator().manual_seed(seed), collate_fn=collate_feeds,
                         num_workers=0, pin_memory=device == "cuda")
    args = SimpleNamespace(batch_size=64, device=device)
    report = {"state": "running", "arm": arm, "seed": seed, "precision": "float32",
              "initial_training_rng_sha256": rng_hash(device), "parameters": sum(p.numel() for p in model.parameters()),
              "coverage": {"val": val.coverage, "test": test.coverage}, "history": []}
    best = float("-inf")
    for epoch in range(21):
        row = {"epoch": epoch}
        if epoch:
            row["rng_before_epoch_sha256"] = rng_hash(device)
            row["learning_rate"] = scheduler.get_last_lr()[0]
            row.update(train_epoch(model, batches, optimizer, device))
            scheduler.step()
        row["tuning"] = measure(predictions(model, val, indices["tuning"], args))
        if row["tuning"]["ndcg"] > best:
            best = row["tuning"]["ndcg"]
            report["selected_epoch"] = epoch
            torch.save({"state_dict": model.state_dict(), "model_params": initial["model_params"],
                        "normalization": initial["normalization"], "feature_names": initial["feature_names"],
                        "epoch": epoch, "arm": arm, "fine_tuning_seed": seed}, output / "model.pt")
        report["history"].append(row)
        save_json(output / "run.json", report)
        print(json.dumps({"arm": arm, "seed": seed, **row}), flush=True)
    selected = torch.load(output / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(selected["state_dict"])
    if arm == "status_recovery" and torch.count_nonzero(model.history_status.weight[0]):
        raise AssertionError("Known-reference status offset must remain exactly zero")
    outputs = []
    for label, is_tune in (("tuning", True), ("late", False)):
        frame = predictions(model, val, indices[label], args)
        report[label] = measure(frame)
        outputs.append(frame.with_columns(pl.lit(is_tune).alias("tuning")))
    pl.concat(outputs).write_parquet(output / "validation_predictions.parquet", compression="zstd")
    write_submission(predictions(model, test, np.arange(len(test)), args), template, output / "submission.parquet")
    report.update(state="completed", total_optimizer_steps=sum(r.get("steps", 0) for r in report["history"]),
                  selected_optimizer_steps=sum(r.get("steps", 0) for r in report["history"] if r["epoch"] <= report["selected_epoch"]),
                  checkpoint_sha256=sha256(output / "model.pt"))
    save_json(output / "run.json", report)
    return report


def equal_rank_ensemble(frames):
    keys, base, names = ["feed_id", "item_id"], None, []
    for index, frame in enumerate(frames):
        name = f"_rank_{index}"
        frame = frame.sort(keys, descending=[False, True]).with_columns(
            pl.col("score").rank("ordinal").over("feed_id").cast(pl.Float64).alias(name))
        if base is None:
            base = frame.drop("score")
        else:
            if len(frame) != len(base):
                raise ValueError("Ensemble candidate coverage differs")
            for column in ("target", "tuning"):
                if (column in frame.columns) != (column in base.columns):
                    raise ValueError("Ensemble metadata columns differ")
                if column in frame.columns:
                    check = base.select(*keys, column).join(frame.select(*keys, pl.col(column).alias("_check")), on=keys, validate="1:1")
                    if len(check) != len(base) or not check.select((pl.col(column) == pl.col("_check")).all()).item():
                        raise ValueError("Ensemble metadata values differ")
            base = base.join(frame.select(*keys, name), on=keys, how="left", validate="1:1")
            if base[name].null_count():
                raise ValueError("Ensemble candidate keys differ")
        names.append(name)
    return (base.with_columns(pl.mean_horizontal(names).alias("_mean"))
            .sort(["feed_id", "_mean", "item_id"], descending=[False, False, True])
            .with_columns(pl.int_range(1, pl.len() + 1).over("feed_id").cast(pl.Float32).alias("score"))
            .drop(*names, "_mean"))


def paired_table(control, treatment, main, metadata):
    keys = ["feed_id", "item_id"]
    frame = control.rename({"score": "control"})
    for name, other in (("h2", treatment), ("main", main)):
        check = frame.select(*keys, "target", "tuning").join(
            other.select(*keys, pl.col("target").alias("_target"), pl.col("tuning").alias("_tuning")),
            on=keys, how="left", validate="1:1")
        if len(other) != len(frame) or check["_target"].null_count() or not check.select(
            ((pl.col("target") == pl.col("_target")) & (pl.col("tuning") == pl.col("_tuning"))).all()).item():
            raise ValueError("Main, control, and treatment validation metadata differ")
        frame = frame.join(other.select(*keys, pl.col("score").alias(name)), on=keys, validate="1:1")
    frame = frame.join(metadata.select("feed_id", "user_id"), on="feed_id", validate="m:1")
    rows = []
    for part in frame.partition_by("feed_id"):
        fid, user = int(part["feed_id"][0]), int(part["user_id"][0])
        row = {"feed_id": fid, "user_cluster": user if user > 0 else -fid - 1, "tuning": bool(part["tuning"][0])}
        for name in ("control", "h2", "main"):
            row[name + "_ndcg"] = ranking_metrics(part["feed_id"], part["target"], part[name])["ndcg"]
        rows.append(row)
    return pl.DataFrame(rows).sort("feed_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main-root", "train-raw", "val-raw", "test-raw", "val-features", "test-features", "prior-table", "template", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    campaign_path = args.main_root / "campaign.json"
    campaign = json.loads(campaign_path.read_text())
    main_run = json.loads((args.main_root / "seed-666/run.json").read_text())
    if (campaign.get("state") != "completed" or campaign.get("seeds") != [666, 42, 2026]
            or main_run.get("state") != "completed" or len(main_run["pretraining"]["parts"]) != 512):
        raise ValueError("H2 may train only after the full main campaign has completed")
    checkpoint_path = args.main_root / "seed-666/pretrained.pt"
    initial = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (initial.get("epoch") != 0 or initial["model_params"]["history_limit"] != 256
            or len(initial["feature_names"]) != 33):
        raise ValueError("Initial model differs from the frozen H2 architecture")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    args.output.mkdir(parents=True, exist_ok=False)
    lookup, recovery = build_lookup(args.train_raw, (args.val_raw, args.test_raw), 256, args.output)
    base = {}
    for split in ("val", "test"):
        base[split] = FeedData(getattr(args, split + "_raw"), history_limit=256,
                              features=getattr(args, split + "_features"), feature_names=initial["feature_names"], prior_table=args.prior_table)
        base[split].set_normalization(initial["normalization"])
    timestamps = base["val"].feeds["timestamp"].to_numpy()
    indices = {"fit": np.flatnonzero(timestamps <= FIT_END),
               "tuning": np.flatnonzero((timestamps > FIT_END) & (timestamps <= TUNE_END)),
               "late": np.flatnonzero(timestamps > TUNE_END)}
    if {key: len(value) for key, value in indices.items()} != {"fit": 7543, "tuning": 2069, "late": 4811}:
        raise ValueError("Validation split differs from the frozen protocol")
    report = {"state": "running", "protocol_sha256": sha256(HERE / "protocol.json"),
              "initial_checkpoint_sha256": sha256(checkpoint_path), "main_campaign_sha256": sha256(campaign_path),
              "main_validation_sha256": sha256(args.main_root / "ensemble-validation.parquet"),
              "seeds": list(SEEDS), "recovery": recovery, "runs": {},
              "config": {key: str(value) for key, value in vars(args).items()},
              "versions": {"torch": str(torch.__version__), "numpy": np.__version__, "polars": pl.__version__},
              "source_sha256": {path.name: sha256(path) for path in (
                  Path(__file__), HERE / "history_status.py",
                  *(Path(sys.modules[name].__file__) for name in ("neural_model", "neural_data", "neural_train", "evaluate", "item_priors")))}}
    for seed in SEEDS:
        report["runs"][str(seed)] = {}
        for arm in ARMS:
            data = {split: HistoryOverlay(value, getattr(args, split + "_raw"), lookup, arm == "status_recovery")
                    for split, value in base.items()}
            report["runs"][str(seed)][arm] = run_arm(arm, seed, initial, data["val"], data["test"], indices,
                                                      args.output / f"{arm}-seed-{seed}", args.template, args.device)
            save_json(args.output / "run.json", report)
        control, treatment = [report["runs"][str(seed)][arm] for arm in ARMS]
        for key in ("initial_training_rng_sha256", "total_optimizer_steps"):
            if control[key] != treatment[key]:
                raise ValueError(f"Paired training differs in {key}")
        for a, b in zip(control["history"][1:], treatment["history"][1:]):
            if any(a[key] != b[key] for key in ("feed_order_sha256", "rng_before_epoch_sha256", "steps", "learning_rate")):
                raise ValueError("Paired epoch order, RNG, or optimizer budget differs")
        report.setdefault("paired_seed_deltas", {})[str(seed)] = {
            label: treatment[label]["ndcg"] - control[label]["ndcg"] for label in ("tuning", "late")}
    ensembles = {}
    for arm in ARMS:
        ensembles[arm] = equal_rank_ensemble([pl.read_parquet(args.output / f"{arm}-seed-{seed}/validation_predictions.parquet") for seed in SEEDS])
        ensembles[arm].write_parquet(args.output / f"{arm}-validation.parquet", compression="zstd")
        test = equal_rank_ensemble([pl.read_parquet(args.output / f"{arm}-seed-{seed}/submission.parquet") for seed in SEEDS])
        write_submission(test, args.template, args.output / f"submission-{arm}.parquet")
    main_predictions = pl.read_parquet(args.main_root / "ensemble-validation.parquet")
    paired = paired_table(ensembles["control"], ensembles["status_recovery"], main_predictions, base["val"].feeds)
    if len(paired) != 6880:
        raise AssertionError("Primary comparison must include all tuning and late feeds")
    paired.write_parquet(args.output / "per_feed.parquet", compression="zstd")
    report["metrics"] = {}
    for label, is_tune in (("tuning", True), ("late", False)):
        part = paired.filter(pl.col("tuning") == is_tune)
        report["metrics"][label] = {name: float(part[name + "_ndcg"].mean()) for name in ("control", "h2", "main")}
    report.update(state="completed", primary_comparison="h2 minus matched control; main is secondary reference",
                  inference="Common root collector performs clustered uncertainty and joint H1/H2 correction",
                  per_feed_sha256=sha256(args.output / "per_feed.parquet"))
    save_json(args.output / "run.json", report)
    print(json.dumps({"state": "completed", "metrics": report["metrics"]}), flush=True)


if __name__ == "__main__":
    main()
