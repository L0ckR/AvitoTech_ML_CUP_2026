"""Fit or verify the fixed, full randomized-data r02 continuation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from compare import KEYS, SEEDS, checked_scores, digest, independent_ensemble
from evaluate import write_submission
from fit_refit import BATCH, BUDGET, RATE, STEPS, label_hash, prepare_data, run_updates, tensor_hash
from neural_data import FeedData
from neural_model import HistoryRanker
from neural_prepare import write_json
from neural_train import predictions

CODE = Path(__file__).resolve().parent
FULL, TRAIN_ROWS = 14_423, 1_389_971
TEST_FEEDS, TEST_ROWS, SID_FEEDS = 28_595, 2_904_806, 7_704
PREDICTIONS = "submission.parquet"
ARTIFACT = "submission-full-randomized-refit-14423-preserve-sid.parquet"
FIXTURE = "export-fixture-archived-r02-preserve-sid.parquet"


def input_labels(impressions):
    scan = pl.scan_parquet(sorted(impressions.glob("*.parquet")))
    meta = scan.select("feed_id", "timestamp", "user_id").sort("timestamp", "feed_id").collect()
    labels = scan.select(*KEYS, "target").explode("item_id", "target").sort(KEYS).collect()
    if (
        len(meta) != FULL or meta["feed_id"].n_unique() != FULL or len(labels) != TRAIN_ROWS
        or labels.select(pl.struct(KEYS).n_unique()).item() != TRAIN_ROWS
        or not labels["target"].is_in([0, 1]).fill_null(False).all()
    ):
        raise ValueError("Expected every official labeled randomized feed and complete unique binary targets")
    return meta, labels


def make_plan(meta, seed):
    if len(meta) != FULL or meta["feed_id"].n_unique() != FULL or seed not in SEEDS:
        raise ValueError("Expected all randomized feeds and one of the three original seeds")
    generator = np.random.default_rng(seed)
    first, second = generator.permutation(FULL), generator.permutation(FULL)[:BUDGET - FULL]
    plan = np.concatenate([first, second])
    if len(plan) != BUDGET or len(np.unique(plan)) != FULL:
        raise ValueError("Invalid randomized visits or coverage")
    return plan


def load_anchor(original, seed, build):
    path = original / f"seed-{seed}/pretrained.pt"
    if digest(path) != build["anchors"][str(seed)]:
        raise ValueError(f"Unrecognized original production checkpoint for seed {seed}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    norm, names = state["normalization"], state["feature_names"]
    if (
        state["epoch"] != 0 or state["model_params"]["layers"] != 2 or norm["features"] != names
        or len(norm["mean"]) != len(names) or len(norm["scale"]) != len(names)
        or not np.isfinite(norm["mean"]).all() or not np.isfinite(norm["scale"]).all()
        or min(norm["scale"]) <= 0
    ):
        raise ValueError("Expected an original two-layer r02 production anchor with valid normalization")
    model = HistoryRanker(**state["model_params"])
    model.load_state_dict(state["state_dict"], strict=True)
    return state, model


def verify_fit_input(data, meta, labels):
    loaded = data.keys.with_columns(pl.Series("target", data.targets.numpy(), dtype=pl.Int8)).sort(KEYS)
    if not data.feeds.equals(meta) or data.positions is not None or not loaded.equals(labels.cast(loaded.schema)):
        raise ValueError("Randomized loader does not align exactly with original training IDs and targets")


def test_keys(template):
    keys = pl.read_parquet(template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if (len(keys), keys["feed_id"].n_unique(), keys.select(pl.struct(KEYS).n_unique()).item()) != (
        TEST_ROWS, TEST_FEEDS, TEST_ROWS
    ):
        raise ValueError("Unexpected official test key coverage")
    return keys


def raw_test_keys(impressions):
    return (
        pl.scan_parquet(sorted(impressions.glob("*.parquet"))).select(*KEYS).explode("item_id")
        .with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS).collect()
    )


def fit_seed(args, build):
    if digest(args.prepared / "preparation.json") != build["preparation_sha256"]:
        raise ValueError("Expected the pinned r02 prepared inputs")
    prior = args.prepared / "priors/item_priors.parquet"
    if digest(prior) != build["prior_sha256"]:
        raise ValueError("Expected the original canonical r02 prior table")
    template = args.prepared / "sample_submission.parquet"
    if digest(template) != build["template_sha256"]:
        raise ValueError("Prepared template is different from the pinned official template")
    keys = test_keys(template)
    expected = raw_test_keys(args.prepared / "test/impressions")
    if not expected.equals(keys):
        raise ValueError("Prepared test impressions do not match the exact official template")
    meta, labels = input_labels(args.prepared / "val/impressions")
    if label_hash(labels) != build["fit_label_sha256"]:
        raise ValueError("Complete randomized labels differ from the local official archive")
    torch.manual_seed(args.seed)
    state, model = load_anchor(args.original, args.seed, build)
    train = prepare_data(args.prepared, state)
    verify_fit_input(train, meta, labels)
    plan = make_plan(meta, args.seed)
    model.to(args.device)
    result = run_updates(model, train, plan, args.seed, args.device)
    del train
    if (result["actual_steps"], result["observed_feeds"], result["unique_fit_feeds"], result["actual_lr"]) != (
        STEPS, BUDGET, FULL, RATE
    ) or result["ordered_feed_sha256"] != tensor_hash(meta["feed_id"].to_numpy()[plan]):
        raise ValueError("Observed optimizer steps or feed schedule differ from protocol")

    test = FeedData(
        args.prepared / "test", features=args.prepared / "features/test", prior_table=prior,
        history_limit=state["model_params"]["history_limit"], feature_names=state["feature_names"],
    )
    if test.targets is not None or test.positions is not None:
        raise ValueError("Test inference must use unlabeled randomized feeds")
    test.set_normalization(state["normalization"])
    indices = np.lexsort((np.diff(test.offsets), np.diff(test.history_offsets) // 16))
    part = predictions(model, test, indices, SimpleNamespace(device=args.device, batch_size=BATCH))
    output = args.runs / f"seed-{args.seed}"
    args.runs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.runs) as stage:
        dest = Path(stage) / output.name
        dest.mkdir()
        output_model = dest / "model.pt"
        torch.save({
            **state, "state_dict": {name: t.cpu() for name, t in model.state_dict().items()},
            "completed_updates": STEPS, "fit_label_sha256": build["fit_label_sha256"],
        }, output_model)
        visits = meta[plan].select("feed_id", "timestamp").with_columns(
            pl.Series("step", np.repeat(np.arange(1, STEPS + 1, dtype=np.int32), BATCH))
        )
        visits.write_parquet(dest / "fit-occurrences.parquet", compression="zstd")
        write_submission(part, template, dest / PREDICTIONS)
        checked_scores(dest / PREDICTIONS, keys)
        value = {
            "state": "completed", "seed": args.seed, "device": args.device, "held_out_randomized_feeds": 0,
            "build_sha256": digest(CODE / "build.json"), "anchor_sha256": build["anchors"][str(args.seed)],
            "fit_label_sha256": build["fit_label_sha256"], "pass_sizes": [FULL, BUDGET - FULL], **result,
            "model_sha256": digest(output_model), "prediction_sha256": digest(dest / PREDICTIONS),
            "fit_occurrences_sha256": digest(dest / "fit-occurrences.parquet"),
        }
        write_json(dest / "run.json", value)
        dest.rename(output)
    return value


def source_predictions(runs, build, fixture):
    for seed in SEEDS:
        directory = runs / f"seed-{seed}"
        path = directory / PREDICTIONS
        if fixture:
            required = build["fixture_predictions"][str(seed)]
        else:
            fit = json.loads((directory / "run.json").read_text())
            expected = {
                "state": "completed", "seed": seed, "held_out_randomized_feeds": 0,
                "build_sha256": digest(CODE / "build.json"), "anchor_sha256": build["anchors"][str(seed)],
                "fit_label_sha256": build["fit_label_sha256"], "actual_steps": STEPS, "observed_feeds": BUDGET,
                "unique_fit_feeds": FULL, "actual_lr": RATE, "dtype": "float32",
            }
            if any(fit.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Missing verified full-fit receipt for seed {seed}")
            required = fit["prediction_sha256"]
        if digest(path) != required:
            raise ValueError(f"Prediction file does not match the expected run for seed {seed}")
        yield str(seed), path, required


def export(output, template, runs, build, fixture=False):
    sid = CODE / build["sid_file"]
    if digest(template) != build["template_sha256"] or digest(sid) != build["sid_sha256"]:
        raise ValueError("Expected the pinned test template and exact public SID artifact")
    keys = test_keys(template)
    sizes = keys.group_by("feed_id").len().sort("feed_id")["len"].to_numpy()
    selected = (51 <= sizes) & (sizes <= 119)
    if int(selected.sum()) != SID_FEEDS:
        raise ValueError("Unexpected test coverage for the public SID gate")
    gate = np.repeat(selected, sizes)
    sources = list(source_predictions(runs, build, fixture))
    rank = independent_ensemble([checked_scores(path, keys) for _, path, _ in sources])
    fixed = checked_scores(sid, keys)["score"].to_numpy()
    result = np.where(gate, fixed, rank).astype(np.float32, copy=False)
    file = FIXTURE if fixture else ARTIFACT
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        dest = Path(stage) / output.name
        dest.mkdir()
        write_submission(keys.with_columns(pl.Series("score", result)), template, dest / file)
        replay = checked_scores(dest / file, keys)
        actual = replay["score"].to_numpy()
        np.testing.assert_array_equal(actual[gate].view(np.uint32), fixed[gate].view(np.uint32))
        np.testing.assert_array_equal(actual[~gate], rank[~gate])
        if replay.select(pl.struct("feed_id", "score").n_unique()).item() != TEST_ROWS:
            raise ValueError("The candidate must be a strict ranking within each test feed")
        value = {
            "state": "verified_export_fixture" if fixture else "exported",
            "candidate": not fixture, "file": file, "sha256": digest(dest / file), "test_keys": len(keys),
            "test_feeds": len(sizes), "sid_preserved_feeds": int(selected.sum()),
            "sid_preserved_scores_bit_exact": int(gate.sum()), "equal_rank_mean_feeds": int((~selected).sum()),
            "equal_rank_mean_scores": int((~gate).sum()), "public_ndcg": None, "heldout_ndcg": None,
            "source_sha256": {seed: sha for seed, _, sha in sources}, "sid_sha256": build["sid_sha256"],
            "template_sha256": build["template_sha256"],
        }
        write_json(dest / "manifest.json", value)
        dest.rename(output)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    for arg in ("original", "prepared", "runs"):
        fit.add_argument(f"--{arg}", type=Path, required=True)
    fit.add_argument("--seed", type=int, choices=SEEDS, required=True)
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    fit.add_argument("--threads", type=int, default=4)
    for name in ("export", "fixture"):
        cli = commands.add_parser(name)
        for arg in ("runs", "template", "output"):
            cli.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    build = json.loads((CODE / "build.json").read_text())
    if args.command == "fit":
        if (args.runs / f"seed-{args.seed}").exists():
            parser.error("That seed already has an output directory")
        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        result = fit_seed(args, build)
    else:
        if args.output.exists():
            parser.error("That export output directory already exists")
        result = export(args.output, args.template, args.runs, build, fixture=args.command == "fixture")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
