"""Measure collaborative signals inside the validation-day branch of a source ranker."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import adapt, evaluate as ev, train
from .collab_input.adapter import check_coordinates
from .collab_input.evaluate_pair import measure
from .population import features
from .seq_covisits.full import build as seq
from .trajectory_extras import export as trajectory
from avito_ranker.model.checkpoint import Checkpoint, build_ranker


def columns(view):
    if view == "graph":
        return features.NAMES
    return (*features.NAMES, *seq.FIELDS[:3], *trajectory.FIELDS)


def expanded(source, view="graph"):
    torch.manual_seed(adapt.SEED)
    ck = Checkpoint(source.config, source.state_dict(), inference_domain=source.inference_domain)
    model = build_ranker(ck, n_finetune_extras=len(columns(view)))
    model.use_validation_domain()
    return model


def full_receipt(split):
    card_path = seq.HERE / ("build.json" if split == "val" else "build-test.json")
    report = json.loads(card_path.read_text())
    if (report["query_split"] != split or report["donor_parts"] != 512
            or report["latest_donor_time"] >= report["earliest_query_time"]
            or list(report["features"]) != list(seq.FIELDS)):
        raise ValueError("The full co-visitation source or temporal cutoff has changed")
    digest = hashlib.sha256()
    trajectory_digest = hashlib.sha256()
    for part in train.parts(split):
        array = np.load(seq.WORK / f"{split}-{int(part):03d}.npy", mmap_mode="r")
        digest.update(array.tobytes())
        traj = trajectory.WORK / split / f"{int(part):03d}.parquet"
        trajectory_digest.update(f"{int(part):03d} {ev.sha(traj)}\n".encode("ascii"))
    if digest.hexdigest() != report["feature_sha256"]:
        raise ValueError("The full co-visitation feature digest has changed")
    trajectory_card = json.loads(Path(trajectory.__file__).with_name(f"export-{split}.json").read_text())
    trajectory_sha = trajectory_digest.hexdigest()
    if (trajectory_sha != trajectory_card["aggregate_file_sha256"]
            or not trajectory_card["all_official_keys_match"]
            or trajectory_card["frozen_checkpoint_sha256"] != trajectory.CHECKPOINT_SHA):
        raise ValueError("Trajectory inputs disagree with the frozen feature export")
    return dict(donor_sha=report["donor_shard_digest"], query_sha=report["feature_sha256"],
                trajectory_model=trajectory.CHECKPOINT_SHA, trajectory_book=trajectory.BOOK_SHA,
                trajectory_features_sha=trajectory_sha)


def factory(device, arm, view="graph"):
    def for_shard(shard):
        values = None
        if arm == "real":
            check_coordinates(shard)
            stored = np.load(features.stage_one(shard.split, shard.part), mmap_mode="r")
            if stored.shape != (len(shard.iid), features.DIM) or stored.dtype != np.float16:
                raise ValueError("Population scores disagree with the input shard")
            if view == "all":
                raw = np.load(seq.WORK / f"{shard.split}-{int(shard.part):03d}.npy", mmap_mode="r")
                if raw.shape != (len(stored), len(seq.FIELDS)) or not np.isfinite(raw).all() or raw.min() < 0:
                    raise ValueError("Invalid co-visitation inputs")
                stored = np.column_stack((stored, np.log1p(raw[:, :3]), trajectory.read_matrix(shard)))
            values = torch.tensor(stored, device=device)

        def convert(block, ids, lut):
            batch = train.convert(block, ids, lut)
            if values is None:
                extra = batch.inputs.new_zeros((*batch.candidate_mask.shape, len(columns(view))))
            else:
                extra = values[batch.candidate_row].float().clamp_(-10., 10.)
                extra.masked_fill_(~batch.candidate_mask[..., None], 0.)
            return replace(batch, finetune_extras=extra)
        return convert
    return for_shard


def save(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        torch.save(content, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.cuda_memory_gib:
        if args.device != "cuda" or args.cuda_memory_gib <= 0:
            raise ValueError("A GPU memory limit requires CUDA and a positive size")
        total = torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., args.cuda_memory_gib*2**30/total))
    source, sha = adapt.load_source(args)
    source = source.cpu().eval()
    roster, roster_sha = adapt.fit_roster()
    tag = f"{args.source}-domain-{args.view}"
    work = train.WORK / tag
    work.mkdir(parents=True, exist_ok=True)
    report_path = ev.HERE / f"{tag}-{args.step}-pair.json"
    previous = json.loads(report_path.read_text()) if args.split == "test" else None
    if previous and not previous["passes_predeclared_checks"]:
        raise ValueError("Real and control failed the paired validation comparison")
    provenance = full_receipt(args.split) if args.view == "all" else {}
    if previous:
        if previous["source_sha"] != sha or previous["fit_sha"] != roster_sha:
            raise ValueError("Test lineage differs from the evaluated validation fit")
        for key in ("donor_sha", "trajectory_model", "trajectory_book"):
            if previous["features"].get(key) != provenance.get(key):
                raise ValueError(f"Different feature source for test: {key}")
    bank = train.get_bank(args.split, args.bank_mode, args.device)
    base = train.PRED / f"{args.source}-{args.step}-{args.split}.parquet"
    if not base.exists():
        train.predict(source.to(args.device), args.split, bank, args.source, args.step, args)
        source.cpu()
    paths, weights = {}, {}
    for arm in (("zero", "real") if args.split == "val" else ("real",)):
        ck = work / f"{arm}-{args.step}.pt"
        converter = factory(args.device, arm, args.view)
        model = expanded(source, args.view).to(args.device)
        recipe = dict(source_sha=sha, fit_sha=roster_sha, fields=list(columns(args.view)),
                      training_inputs=previous["features"] if previous else provenance,
                      arm=arm, feature_lr_multiplier=10, val_domain=True, train_seed=adapt.SEED)
        if not ck.exists():
            if args.split != "val":
                raise FileNotFoundError(ck)
            log = adapt.finetune(model, roster, bank, args, converter_for=converter)
            save(ck, dict(model=model.state_dict(), recipe=recipe, log=log))
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError("Unexpected adaptation checkpoint lineage")
        weights[arm] = ev.sha(ck)
        if previous and previous["checkpoints"][arm] != weights[arm]:
            raise ValueError("Test must use the exact validation checkpoint")
        model.load_state_dict(state["model"], strict=True)
        name = f"{tag}-{arm}"
        train.predict(model, args.split, bank, name, args.step, args, converter_for=converter)
        raw = train.PRED / f"{name}-{args.step}-{args.split}.parquet"
        paths[arm] = train.PRED / f"{name}-half-{args.step}-{args.split}.parquet"
        adapt.half_mix(base, raw, paths[arm], args.split)
        del model
    if args.split == "val":
        result = measure(paths["real"], paths["zero"])
        result.update(source_sha=sha, fit_sha=roster_sha, checkpoints=weights,
                      features=provenance,
                      source_prediction_sha=ev.sha(base), branch=[.5, .5])
        ev.write_report(report_path, result)
        for wave, values in result["waves"].items():
            print(wave, values["ndcg"], flush=True)
        print("eligible", result["passes_predeclared_checks"], "weight", result["shared_weight"])
    else:
        dest = ev.HERE / f"submission-{tag}-{args.step}.parquet"
        receipt = ev.build_test(paths["real"], dest, previous["shared_weight"])
        ev.write_report(work / f"{args.step}-test-receipt.json", receipt)
        print(dest, receipt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="full-retrieval-muon42")
    p.add_argument("--step", type=int, default=64)
    p.add_argument("--view", choices=("graph", "all"), default="all")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--bank-mode", choices=("mmap", "device"), default="mmap")
    p.add_argument("--microbatch", type=int, default=64)
    p.add_argument("--cuda-memory-gib", type=float)
    run(p.parse_args())
