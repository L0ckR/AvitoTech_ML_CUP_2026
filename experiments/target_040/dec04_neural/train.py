"""Train a raw-only ranker on a fixed, bounded roster and adapt it on grouped or temporal folds."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data import loader
from avito_ranker.data.flatten import read_feeds
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model.dense import dense_statistics
from avito_ranker.training.finetune import user_folds, check_folds
from avito_ranker.training.loss import mean_listwise_loss
from avito_ranker.training.predict import predict

from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import training_indices, write_array
from ..fdx_pilot.large_subset import compact_subset
from .content import RAW, ContentRanker
from .archive_model import ArchiveRanker, cap_candidates
from .sequence import Sequence

SEED = 1204
CAP = 8192
FEEDS = 128
OUT = Path(".cache/target040/dec04_neural/content")


def evaluation_split(name, history):
    table = read_feeds(name)
    zero_inputs = torch.empty(
        (int(table["M"].sum()), 0), device="cuda", dtype=torch.float16
    )
    with patch.object(loader, "_inputs_on_device", return_value=zero_inputs):
        return loader.load_split(name, RAW, "cuda", history)


def fit(model, data, feed_ids, epochs, rate, source, tag, output):
    rng = np.random.default_rng(SEED)
    published = isinstance(model, ArchiveRanker)
    if source and getattr(model, "sequence", None) is not None:
        groups = [
            {
                "params": [
                    p
                    for k, p in model.named_parameters()
                    if not k.startswith(("sequence.", "sequence_adapter."))
                ],
                "rate_multiplier": 1.0,
            },
            {"params": model.sequence.parameters(), "rate_multiplier": 0.4},
            {"params": model.sequence_adapter.parameters(), "rate_multiplier": 8.0},
        ]
    elif getattr(model, "adapter", None) is None:
        groups = [{"params": model.parameters(), "rate_multiplier": 1.0}]
    else:
        groups = [
            {
                "params": [
                    p
                    for k, p in model.named_parameters()
                    if not k.startswith("adapter.")
                ],
                "rate_multiplier": 1.0,
            },
            {"params": model.adapter.parameters(), "rate_multiplier": 8.0},
        ]
    optimizer = torch.optim.AdamW(
        groups, lr=rate, weight_decay=0.0001 if published else 0.025, fused=True
    )
    total = len(data.plan_batches(feed_ids, CAP, FEEDS)) * epochs
    step = 0
    model.train()
    for epoch in range(epochs):
        batches = data.plan_batches(feed_ids, CAP, FEEDS, shuffle=True, rng=rng)
        for feeds in batches:
            step_rate = (
                rate
                * min((step + 1) / min(200, max(10, total // 12)), 1.0)
                * (0.12 + 0.88 * (1 + math.cos(math.pi * step / total)) / 2)
            )
            for group in optimizer.param_groups:
                group["lr"] = step_rate * group["rate_multiplier"]
            b = data.gather(feeds, with_positions=source)
            if source and published:
                cap_candidates(b)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if source:
                    if published:
                        relevance, order = model(b, with_aux=True)
                        future = 0.0
                    else:
                        relevance, order, future = model(b, with_aux=True)
                    # A separate position-dependent examination term accounts for the higher click rate
                    # of the first displayed items. Inference uses only the candidate relevance.
                    observed = (
                        relevance
                        if published
                        else (
                            relevance
                            - 0.55 * torch.log1p(b.position.float().clamp_min(0) / 8)
                        )
                    )
                    main = mean_listwise_loss(observed, b.target, b.candidate_mask)
                    pos_weight = 1 / (1 + b.position.float().clamp_min(0))
                    aux = mean_listwise_loss(
                        order, pos_weight * b.candidate_mask, b.candidate_mask
                    )
                    loss = main + 0.30 * aux + 0.15 * future
                else:
                    loss = mean_listwise_loss(model(b), b.target, b.candidate_mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step == 1 or step % 500 == 0:
                value = loss.item()
                if not math.isfinite(value):
                    raise ValueError(f"{tag}: loss at {step} is {value}")
                print(f"{tag} step {step}/{total} loss {value:.5f}", flush=True)
        if source:
            dest = output / f"source-epoch{epoch + 1}.pt"
            torch.save(model.state_dict(), dest.with_suffix(".pending"))
            dest.with_suffix(".pending").replace(dest)
    return model


def score(model, data, ids=None):
    return predict(model, data, ids, max_candidates=8192, max_feeds=128)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["source", "source-fp32", "temporal", "oof"])
    parser.add_argument("--source-epochs", type=int, default=3)
    parser.add_argument("--use-epoch", type=int, default=3)
    parser.add_argument(
        "--arch", choices=("content", "e125", "sequence-ranker"), default="content"
    )
    parser.add_argument(
        "--adapt-selected",
        action="store_true",
        help="Use the E125 checkpoint chosen on early validation",
    )
    args = parser.parse_args()
    if args.adapt_selected and (
        args.arch != "e125" or args.mode not in ("temporal", "oof")
    ):
        parser.error("--adapt-selected requires an E125 adaptation stage")
    out = OUT.parent / ("e125-checkpoints" if args.adapt_selected else args.arch)
    weights = out / (
        "selected.pt" if args.adapt_selected else f"source-epoch{args.use_epoch}.pt"
    )
    history = 256 if args.arch == "e125" else 192
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    out.mkdir(parents=True, exist_ok=True)
    model = (ArchiveRanker() if args.arch == "e125" else ContentRanker()).cuda()
    if args.arch == "sequence-ranker":
        model.load_state_dict(torch.load(OUT / "source-epoch3.pt", weights_only=True))
        model.sequence = Sequence().cuda()
        model.sequence.load_state_dict(
            torch.load(OUT.parent / "sequence" / "encoder-epoch3.pt", weights_only=True)
        )
        model.sequence_adapter = torch.nn.Sequential(
            torch.nn.Linear(10, 48), torch.nn.GELU(), torch.nn.Linear(48, 128)
        ).cuda()
        torch.nn.init.zeros_(model.sequence_adapter[-1].weight)
        torch.nn.init.zeros_(model.sequence_adapter[-1].bias)
    if args.mode == "source":
        table = read_feeds("train")
        ids = training_indices(len(table), 630242, 20261202)[:630241]
        assert len(ids) == len(np.unique(ids)) <= len(table) // 5
        manifest = {
            "train": len(table),
            "selected": len(ids),
            "candidate_rows": int(table[ids]["M"].sum()),
            "roster_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
            "source_epochs": args.source_epochs,
            "max_history": history,
            "arch": args.arch,
            "external_scores": False,
            "features": "raw per-request only",
            "seed": SEED,
        }
        print(manifest, flush=True)
        (out / "source.json").write_text(json.dumps(manifest, indent=2))
        data = compact_subset(table, ids, RAW, torch.device("cuda"), history)
        print(data.summary(), flush=True)
        roster = np.arange(data.n_feeds)
        if args.arch == "content":
            mean, std = dense_statistics(data, roster, RAW, n_batches=16)
            model.dense_mean.copy_(mean)
            model.dense_std.copy_(std.clamp_min(0.01))
        source_rate = {"content": 0.0007, "e125": 0.001, "sequence-ranker": 0.0001}[
            args.arch
        ]
        fit(model, data, roster, args.source_epochs, source_rate, True, "source", out)
        del data
        gc.collect()
        torch.cuda.empty_cache()
    else:
        model.load_state_dict(torch.load(weights, weights_only=True))
    val = evaluation_split("val", history)
    test = evaluation_split("test", history)
    _, fit_ids, waves = temporal_split()
    report = {}
    if args.mode in ("source", "source-fp32"):
        raw_val = score(model, val)
        raw_test = score(model, test)
    elif args.mode == "temporal":
        fit(model, val, fit_ids, 4, 0.00004, False, "temporal", out)
        held = np.logical_or(waves["early"], waves["late"])
        raw_val = np.load(out / "source-val.npy")
        adapted = score(model, val, np.flatnonzero(held))
        held_rows = np.repeat(held, val.feed_sizes)
        raw_val[held_rows] = adapted[held_rows]
        raw_test = score(model, test)
    else:
        raw_val = np.zeros(val.n_candidates, np.float32)
        raw_test = np.zeros(test.n_candidates, np.float32)
        folds = user_folds(val.user_ids, 5)
        check_folds(val.user_ids, folds)
        test_buyers = np.unique(test.user_ids[test.user_ids > 0])
        fit_counts = []
        for idx, (train, held) in enumerate(folds):
            train = train[~np.isin(val.user_ids[train], test_buyers)]
            fit_counts.append(len(train))
            model.load_state_dict(torch.load(weights, weights_only=True))
            fit(model, val, train, 4, 0.00004, False, f"oof-{idx}", out)
            raw_val += score(model, val, held)
            raw_test += score(model, test) / len(folds)
    for name, pred in (("val", raw_val), ("test", raw_test)):
        assert np.isfinite(pred).all()
        write_array(out / f"{args.mode}-{name}.npy", pred)
    per_feed = ndcg_per_feed(
        raw_val, val.targets, val.candidate_offsets, val.feed_sizes
    )
    report = {k: float(per_feed[w].mean()) for k, w in waves.items()}
    if args.mode != "temporal":
        report["all"] = float(per_feed.mean())
        if args.mode == "oof":
            report["fold_fit_slates_after_test_buyer_exclusion"] = fit_counts
    else:
        report["fit_val"] = len(fit_ids)
        report["outside_held"] = (
            "Source-only predictions. Adapted metrics cover early and late."
        )
    if args.adapt_selected:
        report["source_selection"] = (
            "Checkpoint chosen on the 2069 early feeds before adaptation. Late feeds were held out of this choice."
        )
    (out / f"{args.mode}-metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
