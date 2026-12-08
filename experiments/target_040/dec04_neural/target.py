"""Inject independently computed candidate features when adapting the strict content model."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from avito_ranker.data.flatten import rows_of_feeds
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.finetune import check_folds, user_folds

from .content import ContentRanker
from .archive_model import ArchiveRanker
from .train import OUT, SEED, evaluation_split, fit, score, temporal_split, training_indices, write_array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("temporal", "oof"))
    parser.add_argument("--arch", choices=("content", "e125"), default="content")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cache = OUT.parent.parent / "dec04_signal"
    feature_receipt = json.loads((cache / "semantic-receipt.json").read_text())
    graph = Path(
        os.environ.get(
            "AVITO_COLLAB_CACHE",
            "/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_signal_cache/collaborative",
        )
    )
    graph_receipt = json.loads((graph / "receipt.json").read_text())
    ids = np.load(cache / "semantic-train-ids.npy")
    graph_ids = np.load(graph / "fit-fidx.npy")
    panel = training_indices(3151208, 630242, 20261202)[:630241]
    assert np.isin(ids, panel).all() and len(ids) == feature_receipt["train_feeds"]
    assert np.isin(graph_ids, panel).all() and len(graph_ids) == graph_receipt["feeds"]
    source = OUT.parent / args.arch
    output = OUT.parent / f"{args.arch}-target"
    output.mkdir(exist_ok=True)
    table, early_fit, waves = temporal_split()
    history = 192 if args.arch == "content" else 256
    val, test = evaluation_split("val", history), evaluation_split("test", history)
    features = {}
    for split in (val, test):
        columns = [np.load(cache / f"{split.name}-{signal}.npy") for signal in ("features", "semantic")]
        columns.extend(np.load(graph / f"{split.name}-{signal}.npy") for signal in ("graph", "affinity"))
        assert all(x.shape[0] == split.n_candidates and np.isfinite(x).all() for x in columns)
        features[split.name] = torch.from_numpy(np.column_stack(columns)).cuda()
    if args.mode == "temporal":
        held_ids = np.flatnonzero(waves["early"] | waves["late"])
        folds = [(early_fit, held_ids)]
        predictions = np.load(source / "source-val.npy")
    else:
        folds = user_folds(val.user_ids, 5)
        check_folds(val.user_ids, folds)
        predictions = np.zeros(val.n_candidates, np.float32)
    test_scores = np.zeros(test.n_candidates, np.float32)
    split_proof = []
    for fold, (train, held) in enumerate(folds):
        rows = rows_of_feeds(val.candidate_offsets[train], val.feed_sizes[train])
        fit_x = features["val"][torch.from_numpy(rows).cuda()]
        mean, sd = fit_x.mean(0), fit_x.std(0).clamp_min(0.01)
        del fit_x
        for split in (val, test):
            split.finetune_extras = ((features[split.name] - mean) / sd).clamp(-8, 8)
        if args.arch == "content":
            model = ContentRanker().cuda()
            model.load_state_dict(torch.load(source / "source-epoch3.pt", weights_only=True))
            model.adapter = nn.Sequential(nn.Linear(len(mean), 64), nn.GELU(), nn.Linear(64, 128)).cuda()
        else:
            model = ArchiveRanker().cuda()
            model.load_state_dict(torch.load(source / "source-epoch5.pt", weights_only=True))
            model.adapter = nn.Sequential(nn.Linear(len(mean) + 1, 64), nn.GELU(), nn.Linear(64, 1)).cuda()
        nn.init.zeros_(model.adapter[-1].weight)
        nn.init.zeros_(model.adapter[-1].bias)
        fit(model, val, train, 4, 0.00004, False, f"{args.mode}-{fold}", output)
        raw = score(model, val, held)
        rows = rows_of_feeds(val.candidate_offsets[held], val.feed_sizes[held])
        predictions[rows] = raw[rows]
        test_scores += score(model, test) / len(folds)
        split_proof.append(
            {
                "fit_feeds": len(train),
                "held_feeds": len(held),
                "fit_hash": hashlib.sha256(train.astype("<i8")).hexdigest(),
                "held_hash": hashlib.sha256(held.astype("<i8")).hexdigest(),
            }
        )
        del model
    assert np.isfinite(predictions).all() and np.isfinite(test_scores).all()
    for name, pred in (("val", predictions), ("test", test_scores)):
        write_array(output / f"{args.mode}-{name}.npy", pred)
    feed_metric = ndcg_per_feed(predictions, val.targets, val.candidate_offsets, val.feed_sizes)
    report = {name: float(feed_metric[mask].mean()) for name, mask in waves.items()}
    if args.mode == "oof":
        report["all"] = float(feed_metric.mean())
    report["folds"] = split_proof
    report["feature_receipt"] = feature_receipt
    report["graph_receipt"] = graph_receipt
    (output / f"{args.mode}-metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
