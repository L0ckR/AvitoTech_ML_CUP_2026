"""Adapt a compact FDX member on randomized feeds with buyer-disjoint evaluation."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds, read_flat, rows_of_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.ensemble.zscore import feed_rank_z
from avito_ranker.features.names import FINETUNE_EXTRAS
from avito_ranker.features.store import load_input, set_threads
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Checkpoint
from avito_ranker.model.checkpoint import save_checkpoint
from avito_ranker.model.config import MAX_HISTORY, RankerConfig
from avito_ranker.training import finetune as upstream
from avito_ranker.training.predict import predict, tf32_matmul

from neural_prepare import write_json
from .. import validation
from ..full_graph.pool import digest, pair
from ..trajectory import adapter as trajectory


EXTRAS = tuple(name for name in FINETUNE_EXTRAS if not name.startswith("pre_"))
SEED = 951


def temporal_split():
    val, test = (read_feeds(split) for split in ("val", "test"))
    ts = val["timestamp"].to_numpy()
    users = val["user_id"].to_numpy()
    later = ts > validation.FIT_END
    test_users = test["user_id"].to_numpy()
    excluded = np.union1d(users[later & (users > 0)], test_users[test_users > 0])
    fit = np.flatnonzero(~later & ~np.isin(users, excluded))
    waves = {
        "early": later & (ts <= validation.TUNE_END),
        "late": ts > validation.TUNE_END,
    }
    if len(fit) != 7492 or any(
        (int(mask.sum()), int(val["M"].to_numpy()[mask].sum())) != validation.EXPECTED[wave]
        for wave, mask in waves.items()
    ):
        raise ValueError("Unexpected validation waves or buyer exclusions")
    return val, fit, waves


def trajectory_features(folder, split, data):
    features, model_sha = trajectory.read(folder, split)
    feeds = read_feeds(split)
    receipt = json.loads((folder / f"{split}.json").read_text())
    if (receipt["feeds"] != data.n_feeds
            or not np.array_equal(features["feed_id"].to_numpy(), np.repeat(feeds["feed_id"].to_numpy(), data.feed_sizes))
            or not np.array_equal(features["item_id"].to_numpy(), read_flat(split, "cand_item_id"))):
        raise ValueError(f"Trajectory scores differ from official {split} keys or row order")
    fe, new, fe_noid = (features["enc_" + name].to_numpy() * np.float32(8) for name in ("fe", "new", "fe_noid"))
    hmax32, hmax8, idmax32 = (features["enc_" + name].to_numpy() for name in ("hmax32", "hmax8", "idmax32"))
    sizes, offsets = data.feed_sizes, data.candidate_offsets
    no_history = hmax32 == -2
    has_id = idmax32 > -2
    arrays = {
        "pre_fe": fe,
        "pre_fe_z": feed_rank_z(offsets, sizes, fe)[:, 1],
        "pre_new": new,
        "pre_new_z": feed_rank_z(offsets, sizes, new)[:, 1],
        "pre_hmax32_c": np.where(no_history, np.nan, hmax32),
        "pre_hmax8_c": np.where(hmax8 == -2, np.nan, hmax8),
        "pre_fe_noid": fe_noid,
        "pre_id_contrib_v2": fe - fe_noid,
        "pre_idmax32": np.where(has_id, idmax32, np.nan),
        "pre_idmax32_has": has_id.astype(np.float32),
        "pre_hmax32_sent": no_history.astype(np.float32),
    }
    if tuple(arrays) != tuple(name for name in FINETUNE_EXTRAS if name.startswith("pre_")):
        raise ValueError("Unexpected trajectory input families")
    return list(arrays.values()), dict(
        model_sha256=model_sha, scores_sha256=receipt["prediction_sha256"],
        steps=receipt["step"], events_seen=receipt["events_seen"],
    )


def verify_trajectory_corpus(folder, val, test, scores):
    if scores["val"]["model_sha256"] != scores["test"]["model_sha256"]:
        raise ValueError("Trajectory validation and test were scored with different models")
    step = scores["val"]["steps"]
    if folder.name != f"step-{step}":
        raise ValueError("Trajectory folder disagrees with score receipts")
    corpus = folder.parent.parent / "complete.json"
    checkpoint = torch.load(folder.parent / f"model-{step}.pt", map_location="cpu", weights_only=True, mmap=True)
    meta = json.loads(corpus.read_text())
    excluded = np.union1d(val.user_ids[val.user_ids > 0], test.user_ids[test.user_ids > 0])
    corpus_sha = digest(corpus)
    if (checkpoint["recipe"]["corpus_sha"] != corpus_sha or checkpoint["step"] != step
            or any(scores[split]["events_seen"] != checkpoint["events"] for split in scores)
            or meta["excluded_buyers"] != len(excluded)
            or read_feeds("train")["timestamp"].max() >= read_feeds("val")["timestamp"].min()):
        raise ValueError("Expected matched trajectory sources trained before validation with buyer exclusion")
    return dict(corpus_sha256=corpus_sha, history_snapshots=meta["selected"], excluded_buyers=len(excluded),
                encoder_recipe=checkpoint["recipe"], scores=scores)


def attach_temporal_extras(val, test, fit, encoder_dir=None):
    rows = rows_of_feeds(val.candidate_offsets[fit], val.feed_sizes[fit])
    scores = {}

    def values_for(split):
        arrays = [load_input(split.name, name) for name in EXTRAS]
        if encoder_dir is not None:
            learned, scores[split.name] = trajectory_features(encoder_dir, split.name, split)
            arrays.extend(learned)
        return np.column_stack(arrays).astype(np.float32, copy=False)

    values = values_for(val)
    sample = values[rows]
    log_columns = (np.nanmin(sample, axis=0) >= 0) & (np.nanmax(sample, axis=0) > 20)
    sample[:, log_columns] = np.log1p(np.maximum(sample[:, log_columns], 0))
    mean = np.nanmean(sample, axis=0)
    std = np.nanstd(sample, axis=0) + 1e-6
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Missing or non-finite fine-tune normalization")

    def attach(split, matrix):
        matrix[:, log_columns] = np.log1p(np.maximum(matrix[:, log_columns], 0))
        matrix -= mean
        matrix /= std
        np.clip(matrix, -6, 6, out=matrix)
        np.nan_to_num(matrix, nan=0.0, copy=False)
        split.finetune_extras = torch.from_numpy(matrix).to(split.device)

    attach(val, values)
    attach(test, values_for(test))
    scale = dict(log_columns=log_columns.tolist(), mean=mean.tolist(), std=std.tolist())
    return scale, verify_trajectory_corpus(encoder_dir, val, test, scores) if encoder_dir is not None else None


def temporal_adapt(checkpoint, val, test, recipe, args, prefix, score_options, extra_names):
    feed_table, fit, waves = temporal_split()
    scaling, encoder = attach_temporal_extras(val, test, fit, args.trajectory)
    held = np.flatnonzero(np.logical_or(*waves.values()))
    base_file = args.base_scores or args.checkpoint.with_name(args.checkpoint.stem + "-val.npy")
    before = np.load(base_file, allow_pickle=False)
    if before.shape != (val.n_candidates,) or not np.isfinite(before).all():
        raise ValueError(f"Incorrect aligned validation scores in {base_file}")
    val_scores = before.copy()
    test_scores = np.zeros(test.n_candidates, dtype=np.float32)
    held_rows = rows_of_feeds(val.candidate_offsets[held], val.feed_sizes[held])
    val_scores[held_rows] = 0
    with tf32_matmul(True):
        for seed in range(SEED, SEED + recipe.seeds):
            model = upstream.train_fold_model(checkpoint, val, fit, seed, recipe)
            print(f"Finished temporal adaptation for seed {seed}", flush=True)
            # Keep the original inference batches so padding cannot shift the comparison.
            val_scores[held_rows] += predict(model, val, **score_options)[held_rows] / recipe.seeds
            test_scores += predict(model, test, **score_options) / recipe.seeds
            save_checkpoint(prefix.with_name(prefix.name + f"-seed{seed}.pt"), model,
                            extras=list(extra_names), scaling=scaling, max_history=val.max_history)
            del model
    before_ndcg, after_ndcg = [
        ndcg_per_feed(values, val.targets, val.candidate_offsets, val.feed_sizes)
        for values in (before, val_scores)
    ]
    feed = feed_table["feed_id"].to_numpy()
    details = {}
    for wave, mask in waves.items():
        a, b = after_ndcg[mask], before_ndcg[mask]
        details[wave] = dict(feeds=int(mask.sum()), before=float(b.mean()), after=float(a.mean()),
                             paired=pair(a, b, val.user_ids[mask], feed[mask]))
    proof = dict(fit_feeds=len(fit), held_feeds=len(held), waves=details, scaling=scaling, scoring=score_options,
                 base_scores_sha256=digest(base_file),
                 val_outside_held="copied unadapted predictions, exclude from adapter evaluation")
    if encoder is not None:
        proof["trajectory_encoder"] = encoder
    return val_scores, test_scores, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-scores", type=Path)
    parser.add_argument("--mode", choices=("temporal", "oof"), default="temporal")
    parser.add_argument("--trajectory", type=Path, help="Frozen encoder step folder with aligned val and test scores")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.seeds) < 1:
        parser.error("--epochs and --seeds must be positive")
    if args.trajectory is not None and args.mode != "temporal":
        parser.error("--trajectory requires --mode temporal")
    torch.set_num_threads(2)
    set_threads(2)
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint = Checkpoint(RankerConfig.from_dict(raw["config"]), raw["model"])
    max_history = raw.get("max_history", MAX_HISTORY)
    recipe = replace(upstream.load_finetune_recipe(), epochs=args.epochs, seeds=args.seeds)
    val, test = (load_split(split, checkpoint.config.view, args.device, max_history) for split in ("val", "test"))
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = f"trajectory-{args.mode}" if args.trajectory is not None else args.mode
    prefix = args.output / f"{args.checkpoint.stem}-{suffix}"
    extra_names = FINETUNE_EXTRAS if args.trajectory is not None else EXTRAS
    if args.mode == "temporal":
        recipe = replace(recipe, warmup_steps=15)
        settings = raw.get("run", {}).get("args", {})
        score_options = {key: settings.get(key, getattr(recipe, key)) for key in ("max_candidates", "max_feeds")}
        val_scores, test_scores, proof = temporal_adapt(checkpoint, val, test, recipe, args, prefix,
                                                        score_options, extra_names)
    else:
        scaling = val.attach_finetune_extras(EXTRAS)
        test.attach_finetune_extras(EXTRAS, scaling)
        result = upstream.finetune(checkpoint, val, test, recipe)
        val_scores, test_scores = result.val_scores, result.test_scores
        proof = dict(val_ndcg_before=result.val_ndcg_before, val_ndcg_after=result.val_ndcg_after,
                     folds=[asdict(fold) for fold in result.folds])
    for split, scores in (("val", val_scores), ("test", test_scores)):
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite {split} predictions")
        file = prefix.with_name(prefix.name + f"-{split}.npy")
        pending = file.with_suffix(".pending.npy")
        np.save(pending, scores, allow_pickle=False)
        pending.replace(file)
        proof[f"{split}_sha256"] = digest(file)
    proof.update(recipe=asdict(recipe), extras=list(extra_names), checkpoint_sha256=digest(args.checkpoint),
                 max_history=max_history, mode=args.mode)
    write_json(prefix.with_suffix(".json"), proof)
    print(proof.get("waves", proof.get("val_ndcg_after")), flush=True)


if __name__ == "__main__":
    main()
