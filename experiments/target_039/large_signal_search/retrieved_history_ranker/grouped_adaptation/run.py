"""Fine-tune an archived graph source with the original full-network trainer."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import polars as pl
import torch

from . import features
from .dataset import Split
from .. import evaluate as ev, train
from ..collab_input import continue_graph as graph
from ..weight_average import collect, forecast


HERE = Path(__file__).resolve().parent
WORK = train.WORK / "grouped-adaptation"
ISSUED = "6aa75ab66ca63fda80141421630e49574da26c446095021bb53d87ac7d5ef429"


def roster(split, fold):
    if fold == -2:
        from .chronological_mix.roster import indices
        return indices(split)
    if fold == -1:
        return split.temporal_fit()
    from .roster import load_roster
    registry = load_roster()
    order = np.searchsorted(registry.feed, split.slates.feed)
    np.testing.assert_array_equal(registry.feed[order], split.slates.feed)
    is_held = registry.fold[order] == fold
    return tuple(split.time_order(np.flatnonzero(mask)) for mask in (~is_held, is_held))


def work_for(stage, origin="last"):
    if origin == "mean":
        if stage != 512:
            raise ValueError("Mean-origin adaptation requires the verified 512-shard weight window")
        return WORK / "source-512-mean"
    return WORK if stage == 200 else WORK / f"source-{stage}"


def source(seed, stage=200, origin="last"):
    if origin not in ("last","mean") or (origin=="mean" and stage!=512):
        raise ValueError("Unknown weight origin at this stage")
    score_path = forecast.forecast_path("val", stage)
    ref = json.loads(score_path.with_suffix(".json").read_text())
    if ref["config"]["window_end"] != stage or ev.sha(score_path) != ref["sha256"]:
        raise ValueError("Source forecast differs from its recorded stage or digest")
    digest = ref["config"]["sources"][str(seed)][-1]
    from avito_ranker.model import Checkpoint
    if stage == 200:
        path = collect.frame(seed, stage)
        if digest != ev.sha(path):
            raise ValueError("Unexpected graph endpoint for the issued 200 file")
        base, _ = graph.load_source_graph(seed, 128, "cpu")
        state = torch.load(path, weights_only=True, map_location="cpu")
        base.load_state_dict(state["model"], strict=True)
    else:
        base, averaged, origins = forecast.parameters(seed, stage)
        if origins != ref["config"]["sources"][str(seed)]:
            raise ValueError("Source parameters and validation predictions have different origins")
        if origin == "mean":
            from ..weight_average import stream
            base = averaged
            digest = ev.sha(stream.bundle(seed,stage))
            verified = json.loads((collect.HERE/"mean512-test-verified.json").read_text())
            if digest != verified["checkpoint_lineages"][str(seed)]["bundle_sha"]:
                raise ValueError("Source bundle differs from the issued SWA weights")
    return Checkpoint(base.config, base.state_dict(), base.inference_domain), digest


def ids_sha(feeds):
    return hashlib.sha256(np.sort(feeds).astype("<i4").tobytes()).hexdigest()


def save_scores(frame, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        f = Path(tmp.name)
    try:
        frame.write_parquet(f)
        os.replace(f, path)
    finally:
        f.unlink(missing_ok=True)


def train_one(args):
    from .upstream import load
    ft, recipe, planner = load()
    mode = {-2: "inner_temporal", -1: "temporal"}.get(args.fold, f"fold{args.fold}")
    directory = work_for(args.stage,args.origin) / mode
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        val = Split("val", args.device, planner)
        train_ids, held = roster(val, args.fold)
        fit_digest = ids_sha(val.slates.feed[train_ids])
        if args.fold == -1 and fit_digest != "033ccbb768c19904356bea05d03247bc4c3e0227b41756156d5a2fa0eef22285":
            raise ValueError("Wrong purged chronological training set")
        mean, std = val.scaler(train_ids)
        val.apply_scaler(mean, std)
        src, src_sha = source(args.seed, args.stage, args.origin)
        proof = dict(seed=args.seed, source=src_sha, source_stage=args.stage, fold=args.fold,
                     fit_feeds=len(train_ids), fit_sha=fit_digest, held_feeds=len(held),
                     held_sha=ids_sha(val.slates.feed[held]), extra_names=list(features.NAMES),
                     scale_sha=hashlib.sha256(mean.tobytes() + std.tobytes()).hexdigest(),
                     fit_inputs_sha=ev.sha(features.HERE / "inputs-val.json"),
                     published_trainer_blob="7885cafda3f6b3eb0c959c3a05aa0fb521859c9a",
                     fit_random_seed=max(0, args.fold)*1000, device=args.device, threads=torch.get_num_threads())
        if args.origin != "last":
            proof["source_origin"] = args.origin
        out = directory / f"adapted-{args.seed}.pt"
        check = ft.build_ranker(src, n_finetune_extras=len(features.NAMES)).to(args.device)
        check.use_validation_domain()
        # Match native BF16 inference against the archived scores on a complete shard.
        first, start = next(iter(val.feeds_by_part.values()))
        selection = np.arange(start, start + len(first))
        column = f"{args.origin}{args.seed}"
        expected = pl.read_parquet(forecast.forecast_path("val", args.stage), columns=[*ev.KEY, column])
        actual = val.predict(check, selection)
        expected = expected.join(actual.select(ev.KEY), on=ev.KEY, how="semi").sort(ev.KEY)
        np.testing.assert_array_equal(actual.select(ev.KEY).to_numpy(), expected.select(ev.KEY).to_numpy())
        if args.device == "cpu":
            np.testing.assert_array_equal(actual["score"].to_numpy(), expected[column].to_numpy())
        del check
        steps = len(val.plan_batches(train_ids, recipe.max_candidates, recipe.max_feeds))
        if not out.exists():
            print(mode, "fit", args.seed, proof["fit_feeds"], "feeds,", steps, "updates per epoch", flush=True)
            started = monotonic()
            model = ft.train_fold_model(src, val, train_ids, proof["fit_random_seed"], recipe)
            graph.save(out, dict(model=model.state_dict(), proof=proof, mean=mean.tolist(), std=std.tolist(),
                                 training_wall_seconds=monotonic()-started, steps=steps*recipe.epochs))
        saved = torch.load(out, map_location="cpu", weights_only=True)
        if saved["proof"] != proof:
            raise ValueError("FT provenance changed")
        model = ft.build_ranker(src, n_finetune_extras=len(features.NAMES)).to(args.device)
        model.use_validation_domain()
        model.load_state_dict(saved["model"], strict=True)
        if args.split == "test":
            del val
            data = Split("test", args.device, planner)
            data.apply_scaler(np.asarray(saved["mean"], "f4"), np.asarray(saved["std"], "f4"))
            selected = None
        else:
            data, selected = val, held
        path = directory / f"{args.seed}-{args.split}.parquet"
        log = path.with_suffix(".json")
        prediction_inputs = ev.sha(features.HERE / f"inputs-{args.split}.json")
        old = json.loads(log.read_text()) if log.exists() else {}
        if not (path.exists() and old.get("sha") == ev.sha(path)
                and old.get("weights_sha") == ev.sha(out) and old.get("prediction_inputs_sha") == prediction_inputs):
            scores = data.predict(model, selected)
            save_scores(scores, path)
            ev.write_report(log, dict(**proof, split=args.split, weights_sha=ev.sha(out), sha=ev.sha(path),
                                      prediction_inputs_sha=prediction_inputs, rows=len(scores), train_seconds=saved["training_wall_seconds"],
                                      optimizer_steps=saved["steps"]))
        print(path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(42, 666), required=True)
    p.add_argument("--stage", type=int, choices=(200, 384, 512), default=200)
    p.add_argument("--origin", choices=("last","mean"), default="last")
    p.add_argument("--fold", type=int, choices=range(-2, 5), default=-1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--split", choices=("val", "test"), default="val")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    train_one(args)
