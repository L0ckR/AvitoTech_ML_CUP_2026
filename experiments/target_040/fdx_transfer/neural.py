"""Transfer FDX inputs into the existing expanded Graph192 temporal fine-tune."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.ensemble.zscore import feed_rank_z
from avito_ranker.features.names import FINETUNE_EXTRAS
from avito_ranker.features.store import load_input, set_threads
from avito_ranker.training import finetune as upstream

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..fdx_pilot.adapt import EXTRAS, trajectory_features, verify_trajectory_corpus
from ..fdx16p20.configure import CACHE, RUN
from ..full_graph import finetune, pool
from ..full_graph.train import atomic_save
from ..swing.measure import ndcg, offsets
from ..warm_adaptation.run import within_feed


KEYS = pool.KEYS


def extra_matrix(data, args, fit=None, mean=None, *, impute=True):
    split = data.which
    feeds = read_feeds(split)
    sizes = feeds["M"].to_numpy().astype("i8")
    index = pl.DataFrame(dict(feed_id=np.repeat(feeds["feed_id"].to_numpy(), sizes),
                              item_id=read_flat(split, "cand_item_id"))).with_row_index("flat_row")
    take = data.keys().join(index, on=KEYS, how="left", validate="1:1", maintain_order="left")["flat_row"]
    if take.null_count() or len(take) != index.height:
        raise ValueError(f"Native FDX and graph keys disagree on {split}")
    take = take.to_numpy()
    native = SimpleNamespace(n_feeds=len(feeds), feed_sizes=sizes, user_ids=feeds["user_id"].to_numpy(),
                             candidate_offsets=feeds["cand_off"].to_numpy())
    learned, trajectory_receipt = trajectory_features(args.trajectory, split, native)
    names = [name for name in EXTRAS if name not in data.extra_names]
    cache = RUN / "artifacts" / "feature_cache"
    caps = {"it_hist_all_luo", *(f"it_hist_et{i}_luo" for i in range(1, 11)), "seq_cv_invd20", "seq_cv_pop"}
    static = [load_input(split, name, folder=cache) for name in names]
    static = [np.log1p(value) if name in caps else value for name, value in zip(names, static, strict=True)]
    mini = args.pilot / f"hybrid-{split}.npy"
    logits = np.load(mini, allow_pickle=False)
    if logits.shape != (index.height,) or not np.isfinite(logits).all():
        raise ValueError(f"Missing unadapted pilot logits for {split}")
    pilot = feed_rank_z(native.candidate_offsets, sizes, logits)[:, 1]
    extra = np.column_stack([*static, *learned, pilot])[take].astype("f4", copy=False)
    if impute:
        if mean is None:
            fitting = np.repeat(np.isin(np.arange(len(data.feed_sizes)), fit), data.feed_sizes)
            mean = np.nanmean(extra[fitting], axis=0)
        extra = np.where(np.isnan(extra), mean, extra)
    if np.isinf(extra).any() or (impute and np.isnan(extra).any()):
        raise ValueError(f"Missing native FDX values for {split}")
    feature_names = [*names, *(name for name in FINETUNE_EXTRAS if name.startswith("pre_")), "mini_fdx_hybrid_z"]
    sources = dict(trajectory=trajectory_receipt, mini_fdx_sha256=pool.digest(mini),
                   fdx_static_sha256={name: pool.digest(cache / split / f"{name}.npy") for name in names})
    return extra, mean, feature_names, sources, native


def paired_predictions(original, control, model):
    table = original.rename({"score": "original"})
    for name, values in (("cuda_control", control), ("fdx_transfer", model)):
        table = table.join(values.rename({"score": name}), on=KEYS, how="left", validate="1:1", maintain_order="left")
    if table.null_count().to_numpy().any() or table.height != original.height:
        raise ValueError("Incomplete paired graph predictions")
    starts, _ = offsets(table["feed_id"].to_numpy())
    bounds = np.r_[starts, len(table)]
    base = within_feed(table["original"].to_numpy(), bounds)
    for name in ("cuda_control", "fdx_transfer"):
        table = table.with_columns(pl.Series(name + "_half", .5 * (base + within_feed(table[name].to_numpy(), bounds))))
    return table


def measure(data, table, historical, args):
    legacy = pl.read_parquet(historical / "held.parquet", columns=[*KEYS, "adapted", "half_adapted"]).rename(
        {"adapted": "cached_control", "half_adapted": "cached_control_half"})
    columns = ["original", "cuda_control", "fdx_transfer", "cuda_control_half", "fdx_transfer_half",
               "cached_control", "cached_control_half"]
    labels = validation.read_labels(args.raw)
    users = pl.DataFrame(dict(feed_id=data.slates.feed, user_id=data.user_ids))
    frame = table.join(legacy, on=KEYS, how="left", validate="1:1", maintain_order="left").join(
        labels, on=KEYS, how="left", validate="1:1", maintain_order="left").join(
        users, on="feed_id", how="left", validate="m:1", maintain_order="left")
    f, t, u, y = [frame[k].to_numpy() for k in ("feed_id", "timestamp", "user_id", "target")]
    starts, _ = offsets(f)
    if frame.null_count().to_numpy().any():
        raise ValueError("Historical control keys differ from held evaluation")
    comparisons = [("fdx_transfer", "cuda_control"), ("fdx_transfer", "cached_control"),
                   ("fdx_transfer_half", "cuda_control_half"), ("fdx_transfer_half", "cached_control_half")]
    metrics = {name: ndcg(f, y, frame[name].to_numpy()) for name in columns}
    waves = {}
    for name, mask in (("early", t[starts] <= validation.TUNE_END), ("late", t[starts] > validation.TUNE_END),
                       ("held", np.ones(len(starts), bool))):
        waves[name] = dict(feeds=int(mask.sum()), ndcg={key: float(value[mask].mean()) for key, value in metrics.items()},
                           paired={a+"_minus_"+b: pool.pair(metrics[a][mask], metrics[b][mask],
                                                           u[starts][mask], f[starts][mask]) for a, b in comparisons})
    if (waves["early"]["feeds"], waves["late"]["feeds"]) != (2069, 4811):
        raise ValueError("Unexpected temporal evaluation waves")
    return waves


def run(args):
    args.expanded = True
    args.output.mkdir(parents=True, exist_ok=True)
    historical = args.source / f"finetune-{args.step}-expanded"
    history = json.loads((historical / "validation.json").read_text())
    control = history["training"]
    recipe = upstream.load_finetune_recipe()
    source, source_sha = finetune.source(args)
    if (source_sha != control["source_sha"] or args.step != control["step"]
            or pool.digest(historical/"held.parquet") != history["held_sha"]
            or pool.digest(historical/"adapted.pt") != history["adapted_sha"]
            or pool.digest(args.items) != control["items_sha"] or asdict(recipe) != control["recipe"]
            or pool.digest(Path(upstream.__file__)) != control["upstream_sha"]):
        raise ValueError("The original expanded control changed")
    val = finetune.EvaluationSplit("val", args)
    fit, hold = finetune.indices(val, args)
    base_mean, base_std = val.scaler(fit)
    if (len(fit) != 7492 or len(hold) != 6880
            or hashlib.sha256(np.sort(val.slates.feed[fit]).astype("<i4").tobytes()).hexdigest() != control["fit_feed_sha"]
            or hashlib.sha256(base_mean.tobytes()+base_std.tobytes()).hexdigest() != control["scale_sha"]
            or val.extra_names != control["inputs"] or val.expanded_sha != control["expanded_sha"]
            or pool.digest(val.r02_path) != control["source_r02_sha"]):
        raise ValueError("Base inputs, scaling or temporal IDs differ from the original adapter")
    print("Graph192 temporal roster and historical expanded control verified", flush=True)
    original_val_path = args.source / f"mean-{args.step}-val.parquet"
    original_test_path = args.source / f"mean-{args.step}-test.parquet"
    pool.verify_model_pair(original_val_path, original_test_path,
                           json.loads(original_val_path.with_suffix(".json").read_text())["prediction_sha256"])
    original_val = pl.read_parquet(original_val_path, columns=[*KEYS, "score"])
    original_held = val.keys().filter(pl.Series(np.repeat(np.isin(np.arange(len(val.feed_sizes)), hold), val.feed_sizes)))
    original_held = original_held.join(original_val, on=KEYS, how="left", validate="1:1", maintain_order="left").sort(KEYS)
    base_values = val.extra_values
    extra, missing_mean, added, val_sources, native_val = extra_matrix(val, args, fit=fit)
    base_names = val.extra_names
    val.extra_values = np.column_stack([base_values, extra])
    mean, std = val.scaler(fit)
    if not np.array_equal(mean[:len(base_mean)], base_mean) or not np.array_equal(std[:len(base_std)], base_std):
        raise ValueError("Original gradient inputs changed when adding FDX features")
    training = dict(source_sha256=source_sha, historical_control=history, fitting=7492, held=6880,
                    device=args.device, added_columns=added, fdx_pilot_checkpoint_sha256=pool.digest(args.pilot/"hybrid.pt"),
                    val_sources=val_sources, mean=mean.tolist(), std=std.tolist())
    states, held = {}, {}
    for name, names, values, mu, sigma in (
        ("cuda_control", base_names, base_values, base_mean, base_std),
        ("fdx_transfer", [*base_names, *added], val.extra_values, mean, std),
    ):
        val.extra_names, val.extra_values = names, values
        val.apply_scaler(mu, sigma)
        checkpoint = args.output / f"neural-{name}.pt"
        proof = dict(training, arm=name)
        if not checkpoint.exists():
            print(f"Fitting {name} with {len(names)} columns", flush=True)
            model = upstream.train_fold_model(source, val, fit, control["seed"], recipe)
            atomic_save(checkpoint, dict(proof=proof, model=model.state_dict()))
            del model
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["proof"] != proof:
            raise ValueError(f"Saved {name} differs from planned experiment")
        states[name] = saved["model"]
        model = finetune.build_ranker(source, n_finetune_extras=len(names)).to(args.device)
        model.use_validation_domain()
        model.load_state_dict(states[name])
        held[name] = val.predict(model, hold)
        del model
    table = paired_predictions(original_held, held["cuda_control"], held["fdx_transfer"])
    waves = measure(val, table, historical, args)
    report = dict(training=training, waves=waves)
    held_file = args.output / "neural-held.parquet"
    table.write_parquet(held_file)
    report["validation_sha256"] = pool.digest(held_file)
    write_json(args.output / "neural.json", report)
    print({name: part["ndcg"] for name, part in waves.items()}, flush=True)
    del val, base_values, extra
    test = finetune.EvaluationSplit("test", args)
    extra, _, test_added, test_sources, native_test = extra_matrix(test, args, mean=missing_mean)
    if test_added != added or test.expanded_sha != control["expanded_sha"]:
        raise ValueError("Test adapter inputs differ from validation")
    pool.verify_r02_test(test.r02_path, control["source_r02_sha"])
    provenance = verify_trajectory_corpus(args.trajectory, native_val, native_test,
                                           dict(val=val_sources["trajectory"], test=test_sources["trajectory"]))
    base_values = test.extra_values
    predictions = {}
    for (name, names, values, mu, sigma) in (
        ("cuda_control", base_names, base_values, base_mean, base_std),
        ("fdx_transfer", [*base_names, *added], np.column_stack([base_values, extra]), mean, std),
    ):
        test.extra_names, test.extra_values = names, values
        test.apply_scaler(mu, sigma)
        model = finetune.build_ranker(source, n_finetune_extras=len(names)).to(args.device)
        model.use_validation_domain()
        model.load_state_dict(states[name])
        predictions[name] = test.predict(model)
        del model
    original_test = pl.read_parquet(original_test_path, columns=[*KEYS, "score"]).sort(KEYS)
    table = paired_predictions(original_test, predictions["cuda_control"], predictions["fdx_transfer"])
    report["test_sources"] = test_sources
    report["trajectory_provenance"] = provenance
    report["test_files"] = {}
    for name in ("cuda_control", "fdx_transfer", "fdx_transfer_half"):
        file = args.output / f"neural-{name}-test.parquet"
        temporary = file.with_suffix(".partial")
        write_submission(table.select(*KEYS, pl.col(name).alias("score")),
                         args.raw/"sample_submission.parquet", temporary)
        temporary.replace(file)
        report["test_files"][name] = dict(path=str(file), sha256=pool.digest(file), rows=table.height)
    write_json(args.output / "neural.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CACHE/"graph192-601")
    parser.add_argument("--raw", type=Path, default=CACHE/"raw/competition")
    parser.add_argument("--r02-dir", type=Path, default=CACHE/"graph-pool")
    parser.add_argument("--items", type=Path, default=CACHE/"item-response/items.parquet")
    parser.add_argument("--pilot", type=Path, default=CACHE/"fdx-pilot-dec02")
    parser.add_argument("--trajectory", type=Path, default=CACHE/"trajectory/causal-65536/encoder192/step-6336")
    parser.add_argument("--output", type=Path, default=CACHE/"fdx-transfer-dec02")
    parser.add_argument("--step", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    set_threads(4)
    run(args)


if __name__ == "__main__":
    main()
