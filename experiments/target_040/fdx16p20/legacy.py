"""Replay the recorded legacy GRU, plateau, cooldown or pseudo-feed member using its original trainer."""
import argparse
from dataclasses import dataclass
import importlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.model.inputs import InputColumn, InputView
from avito_ranker.model.blocks import tf32_matmul
from avito_ranker.paths import path

from .configure import RUN, UPSTREAM
from .encoder_memory import HostArray
from .lineage import catalog
from .ranker_data import host_split, input_columns, keep_train_rows, resident_field


class PlateauSaved(Exception):
    """The upstream trainer has finished writing the initializer used by the cooldown."""


def legacy_tree():
    os.environ["AVITO_PATHS"] = str(Path(os.environ["AVITO_PATHS"]).resolve())
    work = RUN / "legacy"
    tree = RUN / "legacy-tree"
    tree.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    def link(dest, target):
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            dest.symlink_to(target)
        except FileExistsError:
            if not dest.is_symlink() or dest.resolve() != target.resolve():
                raise ValueError(f"Unexpected link {dest}")
    link(work / "<repo>", tree)
    for dest, key in (("data/flat", "data.flat"), ("data/competition", "data.competition"),
                      ("data/feats", "data.feature_cache"), ("nn/feat_cache", "data.feature_cache"),
                      ("eda/labels_position/out/train_prandom.npz", "exploration.probability"),
                      ("nn_x/w12/kd/out/teacher_mean11.npy", "teachers.mean11"),
                      ("nn_x/w12/kd/out/teacher_mean25.npy", "teachers.mean25")):
        link(tree / dest, path(key))
    link(tree / "src", UPSTREAM / "lab/src")
    os.chdir(work)
    return tree


@dataclass(frozen=True)
class RawRank:
    file: str
    def scale(self, values):
        return np.nan_to_num(values.astype(np.float32), nan=0.)


def legacy_column(name):
    if name.startswith("has:"):
        return InputColumn(name[4:], "presence")
    if name.endswith("_rk"):
        return RawRank(name)
    scaling = ("clip_5" if name.endswith("_z") else
               "log_count" if name.startswith(("seq_cv", "it_hist")) else "clip_10")
    return InputColumn(name, scaling)


def bind_split(target,split,table):
    """Expose the release's flat data through the field names used by its archived trainers."""
    target.split,target.device,target.max_hist=split.name,split.device,split.max_history
    target.feeds=table
    target.n,target.n_cand,target.n_hist=split.n_feeds,split.n_candidates,split.n_history
    target.M_np,target.H_np=split.feed_sizes,split.history_lengths
    target.cand_off_np,target.user_id=split.candidate_offsets,split.user_ids
    target.M,target.H=split.feed_size,split.history_length
    target.cand_off,target.hist_off=split.candidate_offset,split.history_offset
    target.user_emb,target.user0=split.user_embedding,split.is_anonymous
    target.c_emb,target.c_cat,target.c_f=split.candidate_embedding_row,split.candidate_category,split.candidate_numeric
    target.c_tgt,target.target_np,target.c_pos=split.candidate_target,split.targets,split.candidate_position
    target.has_target,target.has_pos=target.c_tgt is not None,target.c_pos is not None
    target.h_emb,target.h_cat=split.history_embedding_row,split.history_category
    target.h_et,target.h_es=split.history_event_type,split.history_event_source
    target.table,target.hist_ext=split.item_table,0
    target.c_item=target.h_item=target.dom=None
    target.xt=split.inputs


def bounded_class(native, force_host=False):
    class BoundedSplit(native):
        def __init__(self, split, device, max_hist=256, verbose=True, **options):
            if split != "train" and not force_host:
                super().__init__(split, device, max_hist, verbose, **options)
                return
            if options.get("hist_ext"):
                raise ValueError("The FDX lineage uses only the official history")
            s = host_split(split, InputView(()), device, max_hist)
            bind_split(self,s,read_feeds(split))
            if verbose:
                print(f"[data] {split}: {self.n:,} feeds, {self.n_cand:,} candidates, {self.n_hist:,} events", flush=True)

        def attach_xt(self, names):
            if self.split != "train" and not force_host:
                return super().attach_xt(names)
            self.xt = input_columns(self.split, [legacy_column(n) for n in names], self.device)

        def load_item_ids(self):
            if self.split != "train" and not force_host:
                return super().load_item_ids()
            read = resident_field if keep_train_rows(self.split) else read_flat
            self.c_item = HostArray(read(self.split, "cand_item_id"), self.device)
            self.h_item = HostArray(read(self.split, "hist_item_id"), self.device)

    return BoundedSplit


def trainer_module(file, *, force_host=False, release=None):
    release=UPSTREAM if release is None else release
    is_pseudo = file.name == "train_full_pk.py"
    code_dir = release / "lab/nn_x/w5" if is_pseudo else file.parent
    sys.path[:0] = [str(file.parent), str(code_dir), str(release / "lab/nn_x/w12/kd/fd")]
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    data = importlib.import_module("data")
    data.SplitData = bounded_class(data.SplitData,force_host=force_host)
    spec = importlib.util.spec_from_file_location("published_member_trainer", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recorded_args(module, stored):
    with patch.object(argparse.ArgumentParser, "parse_args", lambda self: self):
        parser = module.parse()
    defaults = vars(parser.parse_args([]))
    unknown = set(stored) - set(defaults)
    if unknown:
        raise ValueError(f"Trainer does not recognise original arguments: {sorted(unknown)}")
    # argparse validated these values in the published run. Parse them again, including nargs='?' flags.
    arguments = []
    for action in parser._actions:
        key = action.dest
        if key not in stored or stored[key] == defaults[key]:
            continue
        option = action.option_strings[0]
        if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            arguments.append(option)
        else:
            arguments.extend([option, str(stored[key])])
    values = vars(parser.parse_args(arguments))
    if any(values[k] != v for k, v in stored.items()):
        raise ValueError("Reconstructed command differs from the training log")
    return arguments


def training_arguments(arguments,record,tree):
    """Expand the redacted absolute path in the seven published continuation commands."""
    if "initializer" not in record:
        return arguments
    filename=f"{record['initializer']}@{record['initializer_step']}.pt"
    index=arguments.index("--init")+1
    if arguments[index]!="<repo>/nn/ckpt/"+filename:
        raise ValueError("Unexpected initializer in the recorded command")
    source=(tree/"nn/ckpt"/filename).resolve(strict=True)
    return [*arguments[:index],str(source),*arguments[index+1:]]


def teacher_scores(member, tree, record):
    target = RUN / "member-train-scores" / (member + ".npy")
    if target.exists():
        raise FileExistsError(target)
    subfolder = "nn_x/r6" if record["trainer"] == "lab/nn_x/r6/train.py" else "nn"
    checkpoint = tree / subfolder / "ckpt" / (member + ".pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(UPSTREAM / "lab/nn_x/w5"))
    data = importlib.import_module("data")
    data.SplitData = bounded_class(data.SplitData)
    script = UPSTREAM / "lab/nn_x/w12/kd/dump_teacher.py"
    cwd = Path.cwd()
    with TemporaryDirectory(dir=target.parent) as tmp:
        scratch = Path(tmp)
        (scratch / "<repo>").symlink_to(tree)
        (scratch / "out").mkdir()
        try:
            os.chdir(scratch)
            sys.argv = [str(script), member, str(checkpoint)]
            with tf32_matmul(False):
                runpy.run_path(str(script), run_name="__main__")
            scores = scratch / "out" / ("teacher_" + member + ".npy")
            values = np.load(scores, mmap_mode="r")
            if (scores.with_suffix(".n").read_text() != "1" or values.shape != (246745836,)
                    or not np.isfinite(values).all()):
                raise ValueError("Incomplete legacy teacher dump")
            scores.replace(target)
        finally:
            os.chdir(cwd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "train", "teacher-scores", "finetune"])
    p.add_argument("member")
    args = p.parse_args()
    roster = catalog()
    members = {**roster["plateau_initializers"], **roster["teachers"], **roster["students"]}
    record = members[args.member]
    file = UPSTREAM / record.get("trainer", "lab/nn_x/w12/pseudokd/train_full_pk.py")
    if "lab" not in file.parts or record.get("kind") == "popularity_light":
        raise ValueError("This member uses the packaged trainer")
    stored = json.loads((UPSTREAM / record["path"]).read_text())["args"]
    tree = legacy_tree()
    if args.action == "teacher-scores":
        if args.member not in roster["teachers"]:
            raise ValueError("Only a click-label ranker supplies teacher scores")
        teacher_scores(args.member, tree, record)
        return
    module = trainer_module(file)
    arguments = recorded_args(module, stored)
    proof = dict(member=args.member, source=str(file.relative_to(UPSTREAM)),
                 log=record["path"], original_argument_count=len(stored), argv=arguments)
    directory = RUN / "legacy-commands"
    directory.mkdir(exist_ok=True)
    (directory / (args.member + ".json")).write_text(json.dumps(proof, indent=2) + "\n")
    print(args.member, file.name, "verified original arguments", len(stored), flush=True)
    if args.action == "train":
        ckpt = (module.CKPT / (args.member + ".pt")).resolve()
        if not ckpt.is_relative_to(tree) or ckpt.exists():
            raise ValueError(f"Unexpected or existing output checkpoint {ckpt}")
        sys.argv = [str(file), *training_arguments(arguments,record,tree)]
        if args.member in roster["plateau_initializers"]:
            step = record["required_step"]
            snapshot = ckpt.with_name(f"{args.member}@{step}.pt")
            if snapshot.exists():
                saved = torch.load(snapshot,map_location="cpu",weights_only=True)
                if saved["step"]!=step or saved["args"]["variant"]!=args.member or not saved["state_dict"]:
                    raise ValueError(f"Invalid cooldown initializer {snapshot}")
                return
            native_save = torch.save
            def save(obj,target,*a,**kw):
                if isinstance(target,(str,Path)) and Path(target).resolve()==snapshot:
                    if obj["step"]!=step or obj["args"]["variant"]!=args.member:
                        raise ValueError("Initializer checkpoint identity mismatch")
                    pending = snapshot.with_suffix(".pt.pending")
                    native_save(obj,pending,*a,**kw)
                    pending.replace(snapshot)
                    raise PlateauSaved
                native_save(obj,target,*a,**kw)
            with patch.object(torch,"save",save):
                try:
                    module.main()
                except PlateauSaved:
                    print("Saved upstream cooldown initializer",snapshot,flush=True)
                else:
                    raise RuntimeError(f"Missing native initializer at step {step}")
        else:
            module.main()
    if args.action == "finetune":
        if file.name != "train_full_pk.py":
            raise ValueError("The original w5 fine-tune here is for pseudo-feed students")
        tag = args.member + "_n2cpv3s3"
        if any((module.PREDS / f"nn_{tag}_{s}.npy").exists() for s in ("val_oof", "test")):
            raise FileExistsError(tag)
        sys.argv = ["finetune.py", "--variant", args.member, "--out", tag, "--extra", "n2c_pre_v3",
                    "--lr", "5e-5", "--epochs", "4", "--decay", "cos", "--ema", "0.99",
                    "--ema_start", "0.5", "--u0_singleton", "--seeds", "3"]
        runpy.run_path(str(UPSTREAM / "lab/nn_x/w5/finetune.py"), run_name="__main__")


if __name__ == "__main__":
    main()
