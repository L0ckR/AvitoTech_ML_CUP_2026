"""Restore the original six encoder input definitions using the frozen bounded sequence model."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.features.trajectory_encoder.inputs import clip_safe
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig, N_COMPUTED_COLUMNS
from avito_ranker.model.inputs import InputView
from avito_ranker.training.train import TrainingRecipe
from avito_ranker.paths import recipe_dir
from ..dec04_native.panel import OUT as NATIVE
from ..dec04_neural.sequence import Sequence, LOW_NAMES
from ..dec04_neural.pretrain import CACHE
from ..dec04_bounded_features import covis_inputs
from ..dec04_bounded_features.native import JoinedInputs
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import training_indices

OUT = NATIVE.parent / "dec05_native_trajectory"
SOURCE = NATIVE / "panel-density160/covis/exam-adapted"


def parent_path():
    receipt = SOURCE / "teacher-choice.json"
    tag = json.loads(receipt.read_text())["checkpoint"] if receipt.is_file() else "swa"
    if tag not in ("early", "swa", "average_234", "average_2345"):
        raise ValueError(f"Unrecognized source checkpoint {tag}")
    return SOURCE / f"{tag}.pt"


PARENT = parent_path()
ENCODER = CACHE / "encoder-epoch3.pt"
SEED = 512701
ARM_SIZE = 24576
ARMS = ("control", "shuffled", "trajectory")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_sha(a):
    return hashlib.sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()


def source_panel(table):
    full = training_indices(len(table), 630242, 20261202)[:630241]
    with np.load(NATIVE / "panel-density160.npz") as p:
        np.testing.assert_array_equal(p["roster"], full)
        parent_ids = full[p["adapted"]]
    with np.load(NATIVE.parent / "dec04_shift/density.npz") as p:
        donor, density, prandom = p["ids"], p["ratio"], p["prandom"]
    user = table["user_id"].to_numpy()
    forbidden = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
            user[parent_ids],
        ]
    )
    elig = ~np.isin(donor, parent_ids) & ~np.isin(user[donor], forbidden[forbidden > 0])
    rows = np.flatnonzero(elig)
    priority = np.random.default_rng(SEED).exponential(size=len(rows)) / np.clip(
        density[rows], 0.05, 20
    )
    pick = np.sort(rows[np.argpartition(priority, ARM_SIZE - 1)[:ARM_SIZE]])
    ids = donor[pick]
    if len(np.unique(ids)) != ARM_SIZE or not np.isin(ids, full).all():
        raise ValueError("Bad bounded source panel")
    return (
        ids,
        prandom[pick],
        {
            "raw_train": len(table),
            "common": len(full),
            "ranker_parent": len(parent_ids),
            "eligible": len(rows),
            "selected": len(ids),
            "fidx_sha256": array_sha(ids),
            "known_parent_val_or_test_buyer_overlap": 0,
            "parent_fidx_sha256": array_sha(parent_ids),
        },
    )


def read_parent():
    p = torch.load(PARENT, map_location="cpu", weights_only=True)
    if p["record"]["source_train_feeds"] != 160000:
        raise ValueError("Wrong source checkpoint")
    cfg = RankerConfig.from_dict(p["config"])
    storage = InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    if cfg.view != covis_inputs.expanded(storage):
        raise ValueError("Need rich bounded co-vis FDX")
    return p, cfg, storage


def encoder_cols():
    orig = TrainingRecipe.read(recipe_dir() / "student_wide.toml").model.view
    rows = tuple(c for c in orig.columns if c.file in ENCODER_INPUTS)
    if tuple(c.file for c in rows) != tuple(ENCODER_INPUTS):
        raise ValueError("Unexpected six original FDX inputs")
    return rows


def expand(p, cfg):
    new = replace(cfg, view=InputView(cfg.view.columns + encoder_cols()))
    model = Ranker(new)
    # The native dense encoder stores every raw column first, then rank/z pairs of ranked inputs.
    raw_end = N_COMPUTED_COLUMNS + len(cfg.view.raw)
    new_raw = N_COMPUTED_COLUMNS + len(new.view.raw)
    same = np.r_[np.arange(raw_end), np.arange(cfg.n_dense - raw_end) + new_raw]
    if len(np.unique(same)) != cfg.n_dense or new.n_dense != cfg.n_dense + 9:
        raise ValueError("Unexpected dense remapping")
    state = model.state_dict()
    for key, v in p["model"].items():
        if key in ("dense_mean", "dense_std"):
            state[key][same] = v
        elif key in ("dense_mlp.0.weight", "wide.weight"):
            state[key].zero_()
            state[key][:, same] = v
        else:
            state[key] = v
    model.load_state_dict(state, strict=True)
    return model, new


def from_low(raw, n):
    if raw.shape != (int(n.sum()), len(LOW_NAMES)) or not np.isfinite(raw).all():
        raise ValueError("Unaligned low scores")
    first, second, cosine = (
        raw[:, LOW_NAMES.index(k)].astype("f4")
        for k in ("next_feed_new", "next_new", "hmax32")
    )
    start = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)

    def z(v):
        centered = v - (np.add.reduceat(v, start, dtype="f8") / n)[g]
        return (
            centered / (np.sqrt(np.add.reduceat(centered**2, start) / n) + 1e-9)[g]
        ).astype("f4")

    values = (z(first), z(second), clip_safe(first), clip_safe(second), cosine, first)
    return np.column_stack(
        [c.scale(v) for c, v in zip(encoder_cols(), values, strict=True)]
    ).astype("f2")


def permute(x, n, cat, feed, seed=SEED):
    """Deterministic cyclic permutation of complete six-vectors within each slate and category."""
    g = np.repeat(np.arange(len(n)), n)
    start = n.cumsum() - n
    slot = np.arange(len(x)) - start[g]
    # Hash the pre-display row's position solely as a deterministic RNG key, never as an input.
    u = (
        feed[g].astype("u8") * np.uint64(0x9E3779B185EBCA87)
        + slot.astype("u8")
        + np.uint64(seed)
    )
    u = (u ^ (u >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    u = (u ^ (u >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    order = np.lexsort((u, cat, g))
    cells = g[order] * 64 + cat[order].astype("i8")
    cuts = np.r_[0, np.flatnonzero(np.diff(cells)) + 1, len(order)]
    nxt = np.roll(order, -1)
    nxt[cuts[1:] - 1] = order[cuts[:-1]]
    out = np.empty_like(x)
    out[order] = x[nxt]
    return out, int((nxt != order).sum())


def raw_sequence(model, data, selected=None):
    ids = np.arange(data.n_feeds) if selected is None else np.asarray(selected)
    if len(np.unique(ids)) != len(ids) or not np.array_equal(ids, np.sort(ids)):
        raise ValueError("Sequence feeds need sorted unique local indices")
    n = data.feed_sizes[ids].astype("i8")
    start = n.cumsum() - n
    out = np.full((n.sum(), len(LOW_NAMES)), np.nan, "f4")
    with (
        torch.inference_mode(),
        torch.autocast(
            data.device.type, dtype=torch.bfloat16, enabled=data.device.type == "cuda"
        ),
    ):
        for chunk in data.plan_batches(ids, 8192, 128):
            b = data.gather(chunk)
            _, low, _ = model.affinities(b, export=True)
            sizes = data.feed_sizes[chunk]
            cc = np.searchsorted(ids, chunk)
            rows = np.arange(sizes.sum()) + np.repeat(
                start[cc] - (sizes.cumsum() - sizes), sizes
            )
            out[rows] = low[b.candidate_mask].float().cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Sequence export missing candidate")
    return out


def load_encoder(device):
    proof = json.loads((CACHE / "pretrain.json").read_text())
    exports = json.loads((CACHE / "exports.json").read_text())
    train = read_feeds("train")
    panel = training_indices(len(train), 630242, 20261202)[:630241]
    users = train["user_id"].to_numpy()[panel]
    banned = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    good = ~np.isin(users, banned[banned > 0])
    if (
        proof["roster_sha256"] != array_sha(panel[good])
        or proof["epochs"] != 3
        or tuple(exports["low"]) != LOW_NAMES
    ):
        raise ValueError("Unverified sequence pretraining roster or feature order")
    graph_cache = Path(
        os.environ.get(
            "AVITO_COLLAB_CACHE",
            str(NATIVE.parent / "dec04_signal_cache/collaborative"),
        )
    )
    graph = np.load(graph_cache / "fit-fidx.npy")
    if (
        array_sha(graph) != proof["graph_roster_sha256"]
        or not np.isin(graph, panel[good]).all()
    ):
        raise ValueError(
            "Historical graph geometry used a foreign buyer or a roster outside common20"
        )
    model = Sequence().to(device)
    model.load_state_dict(torch.load(ENCODER, map_location="cpu", weights_only=True))
    model.eval()
    return model, proof


def train_data(table, ids, device, storage, p):
    data = compact_subset(
        table, ids, storage, device, p["record"]["history"], scattered=True
    )
    covis_inputs.attach("train", data, storage, ids)
    return data


def attach(data, base_inputs, view, features):
    # The native loader gathers f16 inputs then promotes them to f32 in its dense block.
    data.inputs = JoinedInputs(base_inputs, torch.from_numpy(features).to(data.device))
    data.view = view
