"""Train or score a history-aware ranker on complete Avito feeds."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Subset

from evaluate import blend_rank_predictions, ranking_metrics, write_submission
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker, ranking_loss


# These are the same chronological boundaries as the released tree ensemble.
FIT_END = 1790110848
TUNE_END = 1790233728


def loader(data, indices, args, shuffle=False):
    return DataLoader(Subset(data, list(map(int, indices))), batch_size=args.batch_size,
                      shuffle=shuffle, collate_fn=collate_feeds,
                      pin_memory=args.device == "cuda", num_workers=0)


def predictions(model, data, indices, args):
    model.eval()
    values = []
    # Float32 scoring avoids manufacturing score ties from bf16 quantization.
    with torch.inference_mode():
        for batch in loader(data, indices, args):
            batch = {key: value.to(args.device, non_blocking=True) for key, value in batch.items()}
            values.append(model(batch)[~batch["candidate_padding"]].float().cpu().numpy())
    rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in indices])
    result = data.keys[rows].with_columns(pl.Series("score", np.concatenate(values), dtype=pl.Float32))
    if data.targets is not None:
        result = result.with_columns(pl.Series("target", data.targets.numpy()[rows], dtype=pl.Int8))
    return result


def measure(frame):
    return ranking_metrics(frame["feed_id"], frame["target"], frame["score"])


def amp_dtype(device):
    if device != "cuda":
        return torch.float32
    # Recent PyTorch versions count emulated BF16 support on T4 as supported.
    # Select BF16 only on Ampere or newer; T4 uses native FP16 with scaling.
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def train_epoch(model, batches, optimizer, args, position_bias=None, scaler=None):
    model.train()
    total, seen = 0.0, 0
    parameters = list(model.parameters()) + (list(position_bias.parameters()) if position_bias is not None else [])
    bounds = torch.tensor([0, 2, 4, 9, 19, 39, 79, 159], device=args.device)
    for batch in batches:
        batch = {key: value.to(args.device, non_blocking=True) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=args.device, dtype=amp_dtype(args.device), enabled=args.device == "cuda"):
            logits = model(batch).float()
            if position_bias is not None:
                buckets = torch.bucketize(batch["position"].contiguous(), bounds)
                logits = logits + position_bias(buckets).squeeze(-1)
            loss = ranking_loss(logits, batch["target"], batch["candidate_padding"], kind=args.loss)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        total += loss.item() * len(logits)
        seen += len(logits)
    return total / seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "predict"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--prior-table", type=Path)
    parser.add_argument("--feature-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--pretrain-raw", type=Path)
    parser.add_argument("--pretrain-features", type=Path)
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--pretrain-learning-rate", type=float, default=0.0005)
    parser.add_argument("--stream-pretrain", action="store_true", help="Load one production shard at a time")
    parser.add_argument("--pretrain-feature-cache", type=Path, help="Scratch cache for on-demand per-shard features")
    parser.add_argument("--pretrain-prior-map", type=Path, help="Manifest with default, overrides, source_parts; paths relative to manifest")
    parser.add_argument("--resume-pretrain", type=Path, help="Resume after a completed production epoch from pretrain-last.pt")
    parser.add_argument("--template", type=Path)
    parser.add_argument("--blend", type=Path, help="Existing candidate scores to blend during prediction")
    parser.add_argument("--neural-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--schedule-epochs", type=int, help="Cosine horizon; keep fixed when refitting a selected epoch count")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--history-limit", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--loss", choices=("listmle", "listnet", "bce", "ndcg"), default="listmle")
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--refit", action="store_true", help="Fit all labeled feeds for a fixed epoch count")
    parser.add_argument("--refit-until", type=int, help="When refitting, limit labels to this timestamp inclusive")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("epochs, patience and batch-size must be positive")
    if args.pretrain_epochs < 1 or (args.schedule_epochs is not None and args.schedule_epochs < args.epochs):
        parser.error("pretrain-epochs must be positive; schedule-epochs cannot be shorter than epochs")
    if args.mode == "predict" and (not args.checkpoint or not args.template):
        parser.error("predict requires --checkpoint and --template")
    if args.refit_until is not None and (not args.refit or args.mode != "train"):
        parser.error("--refit-until requires train --refit")
    if (args.stream_pretrain or args.resume_pretrain or args.pretrain_prior_map) and not args.pretrain_raw:
        parser.error("Streaming, prior map, and resume require --pretrain-raw")
    if (args.pretrain_feature_cache or args.pretrain_prior_map) and not args.stream_pretrain:
        parser.error("Per-shard feature cache and prior overrides require --stream-pretrain")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda" and amp_dtype(args.device) == torch.float16)
    started = time.monotonic()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else None
    names = checkpoint["feature_names"] if checkpoint else None
    if names is None and args.feature_manifest:
        names = json.loads(args.feature_manifest.read_text())["components"][0]["features"]
        names = [name for name in names if name != "category_id"]
    model_params = checkpoint["model_params"] if checkpoint else {
        "history_limit": args.history_limit, "width": args.width,
        "layers": args.layers, "dropout": args.dropout,
    }
    data = FeedData(args.raw, history_limit=model_params["history_limit"],
                    features=args.features, feature_names=names, prior_table=args.prior_table)
    model_params["feature_count"] = len(data.feature_names)
    model = HistoryRanker(**model_params).to(args.device)
    if checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
        data.set_normalization(checkpoint["normalization"])
    if args.mode == "predict":
        result = predictions(model, data, np.arange(len(data)), args)
        if args.blend:
            result = blend_rank_predictions(pl.read_parquet(args.blend), result, args.neural_weight)
        write_submission(result, args.template, args.output)
        print(json.dumps({"output": str(args.output), "rows": len(result), "feeds": len(data)}), flush=True)
        return

    if data.targets is None:
        raise ValueError("Training needs labeled feeds")
    timestamps = data.feeds["timestamp"].to_numpy()
    if args.refit:
        fit_indices = np.arange(len(data)) if args.refit_until is None else np.flatnonzero(timestamps <= args.refit_until)
    else:
        fit_indices = np.flatnonzero(timestamps <= FIT_END)
    tune_indices = np.flatnonzero((timestamps > FIT_END) & (timestamps <= TUNE_END))
    late_indices = np.flatnonzero(timestamps > TUNE_END)
    if not len(fit_indices) or (not args.refit and (not len(tune_indices) or not len(late_indices))):
        raise ValueError("Input must cover the fixed training/tuning/late protocol")
    normalization = checkpoint["normalization"] if checkpoint else data.fit_normalization(fit_indices)
    args.output.mkdir(parents=True, exist_ok=False)
    source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ("neural_train.py", "neural_model.py", "neural_data.py", "evaluate.py",
                                  *( ("neural_stream.py", "features.py", "item_priors.py") if args.stream_pretrain else () ))}
    report = {
        "state": "running", "config": {key: str(value) if isinstance(value, Path) else value
                                         for key, value in vars(args).items()},
        "model_params": model_params, "parameters": sum(p.numel() for p in model.parameters()),
        "feature_names": data.feature_names, "source_sha256": source_hashes,
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__, "polars": pl.__version__},
        "initial_checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "training_precision": str(amp_dtype(args.device)),
        "protocol": {"fit_end": int(timestamps[fit_indices].max()), "tune_end": None if args.refit else TUNE_END,
                     "fit_feeds": len(fit_indices),
                     "tune_feeds": 0 if args.refit else len(tune_indices),
                     "late_feeds": 0 if args.refit else len(late_indices),
                     "late_slice_reused_across_experiments": True},
        "history": [],
    }
    print(json.dumps({"parameters": report["parameters"], "protocol": report["protocol"],
                      "features": len(data.feature_names)}, ensure_ascii=False), flush=True)
    if args.pretrain_raw:
        if checkpoint or args.refit:
            parser.error("Pretraining starts a new run; refit can load its pretrained.pt")
        if args.stream_pretrain:
            from neural_stream import ProductionStream
            production = ProductionStream(
                args.pretrain_raw, history_limit=model_params["history_limit"], feature_names=data.feature_names,
                normalization=normalization, before_timestamp=int(timestamps.min()), batch_size=args.batch_size,
                seed=args.seed, features=args.pretrain_features, feature_cache=args.pretrain_feature_cache,
                prior_table=args.prior_table, prior_map=args.pretrain_prior_map, pin_memory=args.device == "cuda",
            )
            production_report = dict(production.report)
        else:
            production = FeedData(args.pretrain_raw, history_limit=model_params["history_limit"],
                                  features=args.pretrain_features, feature_names=data.feature_names,
                                  prior_table=args.prior_table)
            if production.positions is None or production.targets is None:
                raise ValueError("Production pretraining requires original pos and labels")
            if production.feeds["timestamp"].max() >= data.feeds["timestamp"].min():
                raise ValueError("Production pretraining must precede randomized validation")
            production.set_normalization(normalization)
            batches = loader(production, np.arange(len(production)), args, shuffle=True)
            production_report = {"feeds": len(production), "candidates": len(production.keys), "streaming": False,
                                 "parts": [p.name for p in sorted((args.pretrain_raw / "impressions").glob("*.parquet"))]}
        position_bias = torch.nn.Embedding(9, 1).to(args.device)
        torch.nn.init.zeros_(position_bias.weight)
        pretrain_optimizer = torch.optim.AdamW(
            [{"params": model.parameters()}, {"params": position_bias.parameters(), "lr": 0.01}],
            lr=args.pretrain_learning_rate, weight_decay=args.weight_decay,
        )
        report["pretraining"] = {**production_report, "history": [], "position_upper_bounds": [0, 2, 4, 9, 19, 39, 79, 159],
                                  "position_bias_learning_rate": 0.01,
                                  "position_bias_used_at_inference": False}
        first_epoch = 1
        if args.resume_pretrain:
            resumed = torch.load(args.resume_pretrain, map_location="cpu", weights_only=True)
            config = {key: getattr(args, key) for key in ("seed", "loss", "batch_size", "pretrain_learning_rate", "weight_decay")}
            if resumed["config"] != config or resumed["model_params"] != model_params or resumed["normalization"] != normalization:
                raise ValueError("Pretraining resume configuration differs")
            if resumed["production"] != production_report:
                raise ValueError("Pretraining resume data or priors differ")
            model.load_state_dict(resumed["state_dict"])
            position_bias.load_state_dict(resumed["position_bias_state"])
            pretrain_optimizer.load_state_dict(resumed["optimizer"])
            scaler.load_state_dict(resumed["scaler"])
            torch.set_rng_state(resumed["torch_rng"])
            if args.device == "cuda":
                torch.cuda.set_rng_state_all(resumed["cuda_rng"])
            first_epoch = resumed["pretrain_epoch"] + 1
            report["pretraining"]["history"] = resumed["history"]
            report["pretraining"]["resumed_from"] = str(args.resume_pretrain)
        if first_epoch > args.pretrain_epochs + 1:
            raise ValueError("Resume checkpoint exceeds requested number of production epochs")
        for epoch in range(first_epoch, args.pretrain_epochs + 1):
            if args.stream_pretrain:
                batches = production.epoch(epoch)
            loss = train_epoch(model, batches, pretrain_optimizer, args, position_bias, scaler)
            row = {"pretrain_epoch": epoch, "loss": loss, "elapsed_s": round(time.monotonic() - started, 2)}
            if args.stream_pretrain:
                row["counts"] = production.last_epoch_counts
            report["pretraining"]["history"].append(row)
            partial = args.output / "pretrain-last.pt.partial"
            torch.save({"state_dict": model.state_dict(), "model_params": model_params,
                        "normalization": normalization, "feature_names": data.feature_names,
                        "position_bias_state": position_bias.state_dict(), "optimizer": pretrain_optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if args.device == "cuda" else [],
                        "pretrain_epoch": epoch, "history": report["pretraining"]["history"], "production": production_report,
                        "config": {key: getattr(args, key) for key in ("seed", "loss", "batch_size", "pretrain_learning_rate", "weight_decay")}}, partial)
            partial.replace(args.output / "pretrain-last.pt")
            (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)
        report["pretraining"]["position_bias"] = position_bias.weight.detach().cpu().flatten().tolist()
        torch.save({"state_dict": model.state_dict(), "model_params": model_params,
                    "normalization": normalization, "feature_names": data.feature_names,
                    "epoch": 0}, args.output / "pretrained.pt")
        del production, pretrain_optimizer, position_bias
        if "batches" in locals():
            del batches
        scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda" and amp_dtype(args.device) == torch.float16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.schedule_epochs or args.epochs,
                                                          eta_min=args.learning_rate * 0.1)
    training_loader = loader(data, fit_indices, args, shuffle=True)
    best, stale = float("-inf"), 0
    if (args.pretrain_raw or checkpoint) and not args.refit:
        initial = {"epoch": 0, "tuning": measure(predictions(model, data, tune_indices, args))}
        best = initial["tuning"]["ndcg"]
        report["history"].append(initial)
        report["selected_epoch"] = 0
        torch.save({"state_dict": model.state_dict(), "model_params": model_params,
                    "normalization": normalization, "feature_names": data.feature_names,
                    "epoch": 0}, args.output / "model.pt")
        print(json.dumps(initial), flush=True)
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, training_loader, optimizer, args, scaler=scaler)
        row = {"epoch": epoch, "loss": loss, "learning_rate": scheduler.get_last_lr()[0],
               "elapsed_s": round(time.monotonic() - started, 2)}
        if not args.refit:
            row["tuning"] = measure(predictions(model, data, tune_indices, args))
        improved = args.refit or row["tuning"]["ndcg"] > best
        if improved:
            best = row.get("tuning", {}).get("ndcg", 0)
            stale = 0
            report["selected_epoch"] = epoch
            torch.save({"state_dict": model.state_dict(), "model_params": model_params,
                        "normalization": normalization, "feature_names": data.feature_names,
                        "epoch": epoch}, args.output / "model.pt")
        else:
            stale += 1
        report["history"].append(row)
        (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        scheduler.step()
        if stale >= args.patience:
            break

    if not args.refit:
        selected = torch.load(args.output / "model.pt", map_location=args.device, weights_only=True)
        model.load_state_dict(selected["state_dict"])
        outputs = []
        for split, indices in (("tuning", tune_indices), ("holdout", late_indices)):
            frame = predictions(model, data, indices, args)
            report[split] = measure(frame)
            outputs.append(frame.with_columns(pl.lit(split == "tuning").alias("tuning")))
        pl.concat(outputs).write_parquet(args.output / "validation_predictions.parquet", compression="zstd")
    report["state"] = "completed"
    report["elapsed_s"] = round(time.monotonic() - started, 2)
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("selected_epoch", "elapsed_s", "state", "tuning", "holdout")
                      if key in report}), flush=True)


if __name__ == "__main__":
    main()
