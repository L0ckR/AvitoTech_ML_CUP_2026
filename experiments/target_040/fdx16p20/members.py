"""Train, score and assemble the released FDX teachers using their recorded member identities."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.model import load_ranker
from avito_ranker.paths import path
from avito_ranker.training import teacher, train
from avito_ranker.training.predict import predict, save_scores

from .configure import RUN, UPSTREAM
from .legacy import main as legacy_main
from .lineage import catalog
from .ranker_data import load_split
from . import ranker_pack


def lab(action, member):
    with patch("sys.argv", ["legacy", action, member]):
        legacy_main()


def train_member(member, roster):
    ranker_pack.build("train")
    if member in roster["plateau_initializers"]:
        return lab("train", member)
    record = {**roster["students"], **roster["teachers"]}[member]
    if record.get("kind") == "full_view" or record.get("trainer", "").startswith("lab/"):
        return lab("train", member)
    recipe_name = record.get("recipe", "student_popularity_light.toml")
    recipe = train.TrainingRecipe.read(UPSTREAM / "configs/recipes" / recipe_name)
    if recipe.epochs != record["epochs"]:
        raise ValueError(f"Epoch count does not match {member}")
    with patch.object(train, "load_split", load_split):
        train.train_member(recipe, record["seed"], member)


def one_teacher(member, roster):
    record = roster["teachers"][member]
    if record["trainer"].startswith("lab/"):
        return lab("teacher-scores", member)
    target = RUN / "member-train-scores" / (member + ".npy")
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    ckpt = path("outputs.runs") / "checkpoints" / (member + ".pt")
    device = torch.device("cuda:0")
    model = load_ranker(ckpt, device)
    split = load_split("train", model.config.view, device)
    split.set_domain_mix(train.read_exploration_probability(split.feed_sizes))
    scores = predict(model, split, tf32=False)
    if scores.shape != (split.n_candidates,) or not np.isfinite(scores).all():
        raise ValueError("Incomplete teacher predictions")
    with TemporaryDirectory(dir=target.parent) as tmp:
        pending = save_scores(Path(tmp) / target.name, scores)
        pending.replace(target)


def average(pool_name):
    recipe = teacher.TeacherRecipe.read(UPSTREAM / "configs/recipes" / ("teacher_" + pool_name + ".toml"))
    # First sum the groups in fp32 and in their original order, including the mixed r6 + w5 group.
    for target, members in zip(recipe.dump_files(), recipe.members, strict=True):
        target.parent.mkdir(parents=True, exist_ok=True)
        count_file = teacher.count_file(target)
        if target.exists() and count_file.exists():
            assert count_file.read_text() == str(len(members)) and np.load(target,mmap_mode="r").shape == (246745836,)
            continue
        sources = [np.load(RUN / "member-train-scores" / (m + ".npy"), mmap_mode="r") for m in members]
        if any(a.shape != (246745836,) or a.dtype != np.float32 for a in sources):
            raise ValueError("Invalid inputs to " + target.name)
        with TemporaryDirectory(dir=target.parent) as tmp:
            new = Path(tmp) / target.name
            out = np.lib.format.open_memmap(new, mode="w+", shape=sources[0].shape, dtype=np.float32)
            for lo in range(0, len(out), 1000000):
                span = slice(lo, lo+1000000)
                values = sources[0][span].copy()
                for source in sources[1:]:
                    values += source[span]
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite teacher scores")
                out[span] = values
            del out
            if target.exists():
                existing = np.load(target, mmap_mode="r")
                check = np.load(new, mmap_mode="r")
                if any(not np.array_equal(existing[i:i+1000000], check[i:i+1000000])
                       for i in range(0, len(check), 1000000)):
                    raise ValueError("Existing partial group has different scores")
            else:
                new.replace(target)
            text = Path(tmp) / count_file.name
            text.write_text(str(len(members)))
            text.replace(count_file)
    teacher.build_teacher(recipe)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "teacher-scores", "average"])
    p.add_argument("name")
    args = p.parse_args()
    if args.action == "average":
        if args.name not in ("mean11", "mean25"):
            p.error("Unknown teacher")
        average(args.name)
    else:
        (train_member if args.action == "train" else one_teacher)(args.name, catalog())
