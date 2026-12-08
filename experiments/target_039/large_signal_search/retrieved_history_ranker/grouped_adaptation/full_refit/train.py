"""Train the full graph200 refit or its earlier five-subset time-transfer comparator on CPU."""
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
from time import monotonic

import numpy as np
import polars as pl
import torch

from .external import HERE
from .. import features, run
from ..dataset import Split
from ..upstream import load
from ... import evaluate as ev
from ...collab_input import continue_graph as graph
from ...weight_average import collect


WORK = run.WORK / "full-refit"


def partitions(val, ft):
    early, outer = val.temporal_fit()
    users = val.user_ids[early]
    original = ft.user_folds(users, 5)
    ft.check_folds(users, original)
    result = []
    for fit, omitted in original:
        fit = early[fit]
        if (len(fit) not in (6026, 6027) or len(np.intersect1d(fit, outer))
                or np.intersect1d(val.user_ids[fit][val.user_ids[fit] > 0], val.user_ids[outer]).size):
            raise ValueError("Training and later validation overlap")
        result.append(fit)
    return result, outer


def single(val, ft, recipe, mode, fold, seed, fit, hold):
    directory = WORK / (f"early-fold{fold}" if mode == "early" else "all")
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / f"{seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source, source_sha = run.source(seed, 200)
        mean, std = val.scaler(fit)
        val.apply_scaler(mean, std)
        steps = len(val.plan_batches(fit, recipe.max_candidates, recipe.max_feeds)) * recipe.epochs
        proof = dict(mode=mode, fold=fold, seed=seed, source_sha=source_sha, recipe=asdict(recipe),
                     protocol_sha=ev.sha(HERE / "protocol.md"), fit_sha=run.ids_sha(val.slates.feed[fit]), fit_feeds=len(fit),
                     fit_rows=int(val.feed_sizes[fit].sum()), fit_random_seed=1000 * max(fold, 0),
                     feature_sha=ev.sha(run.HERE / "inputs-val.json"), steps=steps, fine_tune_inputs=list(features.NAMES),
                     scale_sha=hashlib.sha256(mean.tobytes()+std.tobytes()).hexdigest(), device="cpu", threads=torch.get_num_threads())
        checkpoint = directory / f"adapted-{seed}.pt"
        if not checkpoint.exists():
            print("Fit", mode, fold, seed, len(fit), steps, flush=True)
            started = monotonic()
            model = ft.train_fold_model(source, val, fit, proof["fit_random_seed"], recipe)
            graph.save(checkpoint, dict(model=model.state_dict(), proof=proof, mean=mean.tolist(), std=std.tolist(),
                                        training_seconds=monotonic()-started))
            del model
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["proof"] != proof:
            raise ValueError("Training inputs differ from the saved full-refit experiment")
        np.testing.assert_array_equal(np.asarray(saved["mean"], "f4"), mean)
        np.testing.assert_array_equal(np.asarray(saved["std"], "f4"), std)
        note = dict(**proof, weights_sha=ev.sha(checkpoint), training_seconds=saved["training_seconds"])
        if mode == "early":
            model = ft.build_ranker(source, n_finetune_extras=len(features.NAMES))
            model.use_validation_domain()
            model.load_state_dict(saved["model"], strict=True)
            early, _ = val.temporal_fit()
            omitted = early[~np.isin(early, fit)]
            if len(np.intersect1d(val.user_ids[fit][val.user_ids[fit] > 0], val.user_ids[omitted])):
                raise ValueError("Nested OOF evaluation contains a known buyer from its fit")
            targets = {"outer":hold, "held":omitted}
            missing = {}
            for label, group in targets.items():
                path = directory / f"{seed}-{label}.parquet"
                prior = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
                if (not path.exists() or prior.get("sha") != ev.sha(path) or prior.get("weights_sha") != note["weights_sha"]
                        or prior.get("held_sha") != run.ids_sha(val.slates.feed[group])):
                    missing[label] = group
            if missing:
                forecasts = val.predict(model, np.concatenate(list(missing.values())))
                for label, group in missing.items():
                    path = directory / f"{seed}-{label}.parquet"
                    values = forecasts.filter(pl.col("feed_id").is_in(val.slates.feed[group].tolist()))
                    if len(values) != val.feed_sizes[group].sum() or values["feed_id"].n_unique() != len(group):
                        raise ValueError("Wrong prediction coverage")
                    run.save_scores(values, path)
                    ev.write_report(path.with_suffix(".json"), dict(**note, sha=ev.sha(path), scope=label,
                                    held_sha=run.ids_sha(val.slates.feed[group]), held_feeds=len(group), held_rows=len(values)))
        else:
            ev.write_report(directory / f"{seed}-weights.json", note)
        print("Complete", mode, fold, seed, note["weights_sha"], flush=True)


def prepare_plan(val, ft, recipe):
    split, outer = partitions(val, ft)
    full = val.time_order(np.arange(len(val.feed_sizes)))
    fit_early, _ = val.temporal_fit()
    arrays = {"full":full, "early100":fit_early, **{f"early80_fold{k}":ids for k,ids in enumerate(split)}}
    data = {name:dict(feeds=len(ids), rows=int(val.feed_sizes[ids].sum()), sha=run.ids_sha(val.slates.feed[ids]),
                      four_epoch_steps=4*len(val.plan_batches(ids, recipe.max_candidates, recipe.max_feeds))) for name,ids in arrays.items()}
    if data["full"]["feeds"] != 14423 or data["full"]["rows"] != 1389971 or len(outer) != 6880 or recipe.epochs != 4:
        raise ValueError("Unexpected full-val or early-window experiment")
    proof = dict(protocol_sha=ev.sha(HERE / "protocol.md"), outer=run.ids_sha(val.slates.feed[outer]), subsets=data)
    card = HERE / "plan.json"
    if card.exists() and json.loads(card.read_text()) != proof:
        raise ValueError("Predeclared full-refit roster or sampler changed")
    ev.write_report(card, proof)
    return full, split, outer


def main(mode, requested_fold, seeds):
    ft, recipe, planner = load()
    val = Split("val", "cpu", planner)
    full, split, outer = prepare_plan(val, ft, recipe)
    if mode == "plan":
        print((HERE / "plan.json").read_text(), flush=True)
        return
    for fold in ([requested_fold] if mode == "early" else [-1]):
        for seed in seeds:
            single(val, ft, recipe, mode, fold, seed, full if mode == "all" else split[fold], outer)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("plan", "early", "all"))
    cli.add_argument("--fold", choices=range(5), type=int)
    cli.add_argument("--seed", choices=collect.SEEDS, type=int, nargs="+", default=collect.SEEDS)
    args = cli.parse_args()
    if (args.mode == "early") != (args.fold is not None):
        cli.error("--fold is required for the early comparison")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    main(args.mode, args.fold, args.seed)
