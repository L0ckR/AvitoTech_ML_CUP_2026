"""Train a matched, reduced FDX experiment on chronological competition data."""

import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from avito_ranker.data import loader
from avito_ranker.data.flatten import (
    feed_offsets,
    read_feeds,
    read_flat,
    read_item_embeddings,
    rows_of_feeds,
)
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.features.store import load_input
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train as native
from avito_ranker.training.predict import predict

from ..fdx16p20.ranker_data import host_split
from .large_subset import MIN_FEEDS, compact_subset

RELATIVE = {
    "seq_cv_pop", "seq_cv_norm", "it_hist_et1_luo", "it_hist_et2_luo",
    "ctx_nd_knn_h", "ctx_nd_knn_u", "ctx_hn_soft05", "ctx_hs_mutual",
}
RESUME_INTERVAL = 1000


def training_indices(n_feeds, size, seed):
    if size == 0:
        return np.arange(n_feeds, dtype=np.int64)
    if not 0 < size <= n_feeds:
        raise ValueError(f"--feeds must be in 1..{n_feeds} or 0 for the complete split")
    rng = np.random.default_rng(seed)
    n_blocks = min(64, size)
    boundaries = np.linspace(0, n_feeds, n_blocks + 1, dtype=np.int64)
    counts = np.diff(np.linspace(0, size, n_blocks + 1, dtype=np.int64))
    blocks = []
    for lo, hi, count in zip(boundaries[:-1], boundaries[1:], counts, strict=True):
        first = rng.integers(lo, hi - count + 1)
        blocks.append(np.arange(first, first + count, dtype=np.int64))
    return np.concatenate(blocks)


def compact_train(table, feeds, view, device, max_history):
    selected = table[feeds]
    sizes = selected["M"].to_numpy()
    candidate = rows_of_feeds(selected["cand_off"].to_numpy(), sizes)
    lengths = np.minimum(selected["H"].to_numpy(), max_history)
    stored = np.maximum(1, lengths)
    history = rows_of_feeds(selected["hist_off"].to_numpy(), stored)
    history = np.minimum(history, len(read_flat("train", "hist_emb_idx")) - 1)
    compact = selected.with_columns(
        pl.Series("fidx", np.arange(len(feeds), dtype=np.int32)),
        pl.Series("cand_off", feed_offsets(sizes)),
        pl.Series("hist_off", feed_offsets(stored)),
        pl.Series("H", lengths),
    )
    embeddings = {
        name: np.asarray(read_flat("train", name)[idx])
        for name, idx in (("cand_emb_idx", candidate), ("hist_emb_idx", history))
    }
    embedding_rows = np.unique(np.concatenate([arr[arr >= 0] for arr in embeddings.values()]))
    item_table = read_item_embeddings("train")[embedding_rows]
    for name, ids in embeddings.items():
        embeddings[name] = np.where(ids < 0, -1, np.searchsorted(embedding_rows, ids)).astype(ids.dtype)

    def compact_values(split, name, **_kwargs):
        if name in embeddings:
            return embeddings[name]
        indices = feeds if name == "user_emb" else history if name.startswith("hist_") else candidate
        return np.asarray(read_flat(split, name)[indices])

    dense = np.empty((len(candidate), view.n_inputs), dtype=np.float16)
    for idx, column in enumerate(view.columns):
        dense[:, idx] = column.scale(load_input("train", column.file)[candidate])
    with (
        patch.object(loader, "read_feeds", return_value=compact),
        patch.object(loader, "read_flat", side_effect=compact_values),
        patch.object(loader, "read_item_embeddings", return_value=item_table),
        patch.object(loader, "_inputs_on_device", return_value=torch.from_numpy(dense).to(device)),
    ):
        return loader.load_split("train", view, device, max_history)


def write_array(path, values):
    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    pending.replace(path)


def save_progress(path, state):
    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def exploration_state(explorer):
    sizes = [len(batch) for batch in explorer.plan]
    feed_ids = np.concatenate(explorer.plan) if sizes else np.empty(0, dtype=np.int64)
    return {
        "rng": explorer.rng.bit_generator.state,
        "position": explorer.position,
        "used": explorer.used,
        "offsets": np.cumsum(sizes, dtype=np.int64).tolist(),
        "plan": torch.from_numpy(feed_ids),
    }


def restore_exploration(explorer, state):
    feed_ids = state["plan"].numpy()
    offsets = state["offsets"]
    if offsets:
        explorer.plan = np.split(feed_ids, offsets[:-1])
    else:
        explorer.plan = []
    explorer.rng.bit_generator.state = state["rng"]
    explorer.position, explorer.used = state["position"], state["used"]


def fit(config, data, probability, settings, seed, args, teacher=None, pseudo=False, *, progress=None, resume_key=None):
    torch.manual_seed(seed)
    data.view = config.view
    feeds = np.arange(data.n_feeds, dtype=np.int64)
    rng = np.random.default_rng(seed)
    model = native.Ranker(config).to(data.device)
    restored = None
    if progress is not None and progress.is_file():
        restored = torch.load(progress, map_location="cpu", weights_only=True)
        if restored["identity"] != resume_key:
            raise ValueError(f"Incompatible training progress {progress}")
        model.load_state_dict(restored["model"])
    else:
        model.set_dense_scaling(*native.dense_statistics(data, feeds, config.view, n_batches=16))
    opts = native.build_optimizers(model, settings.learning_rate, settings.weight_decay)
    pools = native.exploration_pool(feeds, probability)
    explorer = native.ExplorationBatches(
        data, pools, settings.exploration_probability, seed + 1, args.max_candidates, args.max_feeds,
    )
    exploration = torch.from_numpy(probability).to(data.device)
    steps_per_epoch = len(data.plan_batches(feeds, args.max_candidates, args.max_feeds))
    steps = steps_per_epoch * args.epochs
    schedule = native.Schedule.from_fraction(
        steps, settings.learning_rate, min(500, max(1, steps // 20)), settings.cooldown_fraction,
    )
    plan_pseudo, head, pseudo_allowed = None, None, None
    if pseudo:
        from .pseudo import PseudoSlates

        plan_pseudo = PseudoSlates.from_ranker(data, seed)
        head = plan_pseudo.make_head()
        opts[0].add_param_group({"params": list(head.parameters()), "weight_decay": 0.0})
        if args.feeds == 0:
            held = native.draw_holdout(probability, data.feed_sizes, 30_000)
            held_users = data.user_ids[held]
            pseudo_allowed = torch.from_numpy(
                ~np.isin(data.user_ids, held_users[held_users > 0]),
            ).to(data.device)
            pseudo_allowed[held] = False
    recipe = replace(settings, teacher_weight=0.5 if teacher is not None else 0.0, max_feeds=args.max_feeds)
    started = time.monotonic()
    pseudo_count = torch.zeros((), dtype=torch.int64, device=data.device)
    step = 0
    if restored is not None:
        step = restored["step"]
        if restored["steps_per_epoch"] != steps_per_epoch or not 0 < step <= steps:
            raise ValueError(f"Incompatible batch schedule in {progress}")
        for opt, state in zip(opts, restored["optimizers"], strict=True):
            opt.load_state_dict(state)
        rng.bit_generator.state = restored["batch_rng"]
        restore_exploration(explorer, restored["exploration"])
        if plan_pseudo is not None:
            head.load_state_dict(restored["pseudo_head"])
            plan_pseudo.generator.set_state(restored["pseudo_rng"])
        pseudo_count.fill_(restored["pseudo_count"])
        torch.set_rng_state(restored["torch_rng"])
        if data.device.type == "cuda":
            torch.cuda.set_rng_state(restored["cuda_rng"], device=data.device)
        started = time.monotonic() - restored["seconds"]
        del restored
        print(f"  resumed after {step}/{steps} updates from {progress}", flush=True)

    start_epoch, first_batch = divmod(step, steps_per_epoch)
    model.train()
    for epoch in range(start_epoch, args.epochs):
        before_plan_rng = rng.bit_generator.state
        batches = data.plan_batches(
            feeds, args.max_candidates, args.max_feeds, shuffle=True, rng=rng,
        )
        if epoch == start_epoch and first_batch:
            batches = batches[first_batch:]
        for batch_feeds in batches:
            native.set_learning_rate(opts, schedule.learning_rate(step))
            if schedule.in_cooldown(step) and len(pools) and explorer.replaces():
                batch_feeds = explorer.next()
            batch = data.gather(batch_feeds, with_positions=True)
            weight = native.position_weight(schedule, step, settings.position_weight, settings.position_weight_end)
            loss = native.training_loss(model, batch, recipe, teacher, exploration, weight)
            if plan_pseudo is not None and not schedule.in_cooldown(step):
                allowed = None if pseudo_allowed is None else pseudo_allowed[batch.feed_index]
                synthetic, _ = plan_pseudo.build(batch, allowed)
                if synthetic is not None:
                    dense = model.dense_features(synthetic)
                    with torch.autocast(data.device.type, dtype=torch.bfloat16):
                        logits = model(synthetic, dense) + head(synthetic.candidate_unit, synthetic.candidate_category)
                    loss = loss + 0.30 * native.listwise_loss(
                        logits, synthetic.target, synthetic.candidate_mask, args.max_feeds,
                    )
                    pseudo_count += synthetic.target[:, 0].sum().long()
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), native.GRADIENT_CLIP)
            for opt in opts:
                opt.step()
            step += 1
            if step == 1 or step % 100 == 0:
                value = loss.item()
                if not np.isfinite(value):
                    raise ValueError(f"Nonfinite loss at step {step}/{steps}")
                print(f"  step {step}/{steps} loss {value:.5f} elapsed {time.monotonic()-started:.1f}s", flush=True)
            epoch_end = step % steps_per_epoch == 0
            if progress is not None and (epoch_end or step % RESUME_INTERVAL == 0):
                save_progress(progress, {
                    "identity": resume_key, "step": step, "steps_per_epoch": steps_per_epoch,
                    "model": model.state_dict(), "optimizers": [opt.state_dict() for opt in opts],
                    "batch_rng": rng.bit_generator.state if epoch_end else before_plan_rng,
                    "exploration": exploration_state(explorer), "pseudo_count": int(pseudo_count.item()),
                    "pseudo_head": None if head is None else head.state_dict(),
                    "pseudo_rng": None if plan_pseudo is None else plan_pseudo.generator.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(data.device) if data.device.type == "cuda" else None,
                    "seconds": time.monotonic() - started,
                })
        print(f"  epoch {epoch+1}/{args.epochs} complete", flush=True)
    stats = {
        "steps": steps,
        "epochs": args.epochs,
        "pseudo_feeds": int(pseudo_count.item()),
        "cooldown_replacements": explorer.used,
        "seconds": time.monotonic() - started,
    }
    return model, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feeds", type=int, default=32768, help="Number of train feeds, or 0 for all")
    parser.add_argument("--sample-seed", type=int, default=20261202)
    parser.add_argument("--seed", type=int, default=951)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--history", type=int, default=256, choices=(128, 192, 256))
    parser.add_argument("--max-candidates", type=int, default=8192)
    parser.add_argument("--max-feeds", type=int, default=128)
    parser.add_argument("--include-encoder", action="store_true", help="Read all six prepared FDX trajectory inputs")
    parser.add_argument("--resume-epochs", action="store_true", help="Save progress every 1000 updates and at epoch boundaries")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--stage", nargs="+", choices=("baseline", "teacher", "fdx", "hybrid", "fdx_kd"),
        default=("baseline", "teacher", "fdx", "hybrid"),
    )
    args = parser.parse_args()
    if min(args.epochs, args.max_feeds) < 1 or args.max_candidates < 320 or args.width < 4 or args.width % 4:
        parser.error("Use positive epochs and feed cap, candidate cap >=320, and a width divisible by four")
    args.output.mkdir(parents=True, exist_ok=True)
    run_lock = None
    if args.resume_epochs:
        run_lock = (args.output / ".training.lock").open("a")
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another training process holds {args.output}") from error
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    recipe_path = recipe_dir() / "student_wide.toml"
    upstream = native.TrainingRecipe.read(recipe_path)
    recipe_sha = hashlib.sha256(recipe_path.read_bytes()).hexdigest() if args.resume_epochs else None
    options = vars(args).copy()
    options.pop("stage")
    options.pop("output")
    options.pop("resume_epochs")
    if not args.include_encoder:
        options.pop("include_encoder")
    manifest = args.output / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text())["args"] != options:
        raise ValueError(f"Training options differ from {manifest}")

    columns = tuple(c for c in upstream.model.view.columns if args.include_encoder or c.file not in ENCODER_INPUTS)
    base_view = InputView(columns)
    relative = InputView(tuple(replace(c, rank_and_z=True) if c.file in RELATIVE else c for c in columns))
    stages = {
        "baseline": (base_view, args.seed, False, False),
        "teacher": (base_view, args.seed + 1, False, False),
        "fdx": (base_view, args.seed, True, True),
        "hybrid": (relative, args.seed, True, True),
        "fdx_kd": (base_view, args.seed, True, False),
    }
    table = read_feeds("train")
    feeds = training_indices(len(table), args.feeds, args.sample_seed)
    probability = native.read_exploration_probability(table["M"].to_numpy())[feeds]
    if args.feeds == 0:
        data = host_split("train", base_view, device, args.history, resident=False)
    elif args.feeds >= MIN_FEEDS:
        data = compact_subset(table, feeds, base_view, device, args.history)
    else:
        data = compact_train(table, feeds, base_view, device, args.history)
    data.set_domain_mix(probability)
    identity = {
        "args": options,
        "feeds": int(data.n_feeds),
        "candidate_rows": int(data.n_candidates),
        "feed_indices_sha256": hashlib.sha256(feeds.tobytes()).hexdigest(),
        "native_input_columns": [c.file for c in columns],
        "relative_input_columns": sorted(RELATIVE),
    }
    manifest_out = manifest.with_suffix(".pending") if args.resume_epochs else manifest
    manifest_out.write_text(json.dumps(identity, indent=2) + "\n")
    if args.resume_epochs:
        manifest_out.replace(manifest)
    print(data.summary(), flush=True)
    del table, feeds

    teacher_scores, teacher_sha = None, None
    for name in args.stage:
        view, seed, distilled, pseudo = stages[name]
        config = replace(upstream.model, d_model=args.width, view=view)
        checkpoint = args.output / f"{name}.pt"
        progress = args.output / f"{name}.progress.pt" if args.resume_epochs else None
        print(f"{name}: seed {seed}, distill {distilled}, pseudo {pseudo}", flush=True)
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["config"] != config.to_dict() or state["run"] != identity:
                raise ValueError(f"Incompatible checkpoint {checkpoint}")
            model = native.Ranker(RankerConfig.from_dict(state["config"])).to(device)
            model.load_state_dict(state["model"])
            del state
        else:
            if distilled and teacher_scores is None:
                teacher_paths = [args.output / f"{member}-train.npy" for member in ("baseline", "teacher")]
                if args.resume_epochs:
                    teacher_sha = {}
                    for path in teacher_paths:
                        with path.open("rb") as stream:
                            teacher_sha[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
                logits = np.array(np.load(teacher_paths[0], mmap_mode="r"))
                logits += np.load(teacher_paths[1], mmap_mode="r")
                logits *= 0.5
                teacher_scores = torch.from_numpy(logits).to(device)
                del logits
            resume_key = dict(run=identity, stage=name, seed=seed, pseudo=pseudo, config=config.to_dict(),
                              schedule_recipe_sha256=recipe_sha,
                              teacher_sha256=teacher_sha if distilled else None)
            model, stats = fit(config, data, probability, upstream, seed, args,
                               teacher_scores if distilled else None, pseudo, progress=progress, resume_key=resume_key)
            final_state = {
                "config": config.to_dict(), "model": model.state_dict(), "max_history": args.history,
                "run": identity, "stats": stats,
            }
            if progress is None:
                pending = checkpoint.with_suffix(".pending")
                torch.save(final_state, pending)
                pending.replace(checkpoint)
            else:
                save_progress(checkpoint, final_state)
            print(f"{name}: {stats}", flush=True)
        if progress is not None:
            progress.unlink(missing_ok=True)

        data.view = view
        splits = ("train", "val", "test") if name in ("baseline", "teacher") else ("val", "test")
        for split in splits:
            path = args.output / f"{name}-{split}.npy"
            if path.exists():
                continue
            scoring = data if split == "train" else loader.load_split(split, view, device, args.history)
            start = time.monotonic()
            scores = predict(
                model, scoring, max_candidates=args.max_candidates, max_feeds=args.max_feeds,
                tf32=split != "train",
            )
            if not np.isfinite(scores).all():
                raise ValueError(f"{name}/{split}: nonfinite logits")
            write_array(path, scores)
            print(f"{name}/{split}: {len(scores):,} scores in {time.monotonic()-start:.1f}s", flush=True)
            del scoring, scores
        del model
    if run_lock is not None:
        run_lock.close()


if __name__ == "__main__":
    main()
