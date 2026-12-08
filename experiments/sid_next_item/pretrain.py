"""Predict the next distinct listing SID from strictly older production history."""

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from quantize import encode, load_vectors
from sid_data import hashes
from sid_model import SIDRanker

K = 64
WINDOW = 8
CUTS = (0, 4, 8, 12)
READ_WIDTH = max(CUTS) + WINDOW + 1
COLUMNS = ("history__item_id", "history__item_id__embedding_idx", "history__category_id")
PAIR_SEED = 17541
EVAL_SEED = 17542


class NextSIDRanker(SIDRanker):
    """Use the same prefix vectors to encode older events and decode a candidate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sid_gain = nn.Parameter(torch.zeros(()))

    def load_sid_state_dict(self, state_dict):
        if "sid_gain" in state_dict:
            raise ValueError("Expected original SID model without the behavioral score")
        self.load_state_dict({**state_dict, "sid_gain": torch.zeros_like(self.sid_gain)})

    def load_baseline_state_dict(self, state_dict):
        keys = ("category.first_sid.weight", "category.full_sid.weight")
        if any(k in state_dict for k in (*keys, "sid_gain")):
            raise ValueError("Expected vanilla baseline parameters")
        own = self.state_dict()
        self.load_sid_state_dict({**state_dict, **{k: torch.zeros_like(own[k]) for k in keys}})

    def sid_context(self, codes, categories):
        """Newest first, packed SID zero is unknown, real codes are 1..4096."""
        valid = codes > 0
        first = torch.where(valid, (codes - 1) // K + 1, 0)
        context = self.category.first_sid(first) + self.category.full_sid(codes)
        # The r02 category supplies a fixed reference space, including at cold start.
        category = F.embedding(categories, self.category.weight.detach())
        context = context + 0.1 * category
        age = torch.arange(codes.shape[1], device=codes.device)
        weights = valid * torch.exp2(-age.float() / 2)
        pooled = (context * weights.unsqueeze(-1)).sum(dim=1)
        return F.layer_norm(pooled, (pooled.shape[-1],))

    def aux_logits(self, context, coarse):
        first = F.linear(context, self.category.first_sid.weight[1:])
        table = self.category.full_sid.weight[1:].reshape(K, K, -1)
        fine = torch.bmm(table[coarse], context.unsqueeze(-1)).squeeze(-1)
        return first, fine

    def forward(self, batch):
        base = super().forward(batch)
        codes = batch["history_sid"][:, :WINDOW]
        valid = (codes >= 0).all(-1) & ~batch["history_padding"][:, :WINDOW]
        packed = torch.where(valid, 1 + K * codes[..., 0] + codes[..., 1], 0)
        context = self.sid_context(packed, batch["history_category"][:, :WINDOW])
        first = F.log_softmax(F.linear(context, self.category.first_sid.weight[1:]).float(), -1)
        pairs = F.linear(context, self.category.full_sid.weight[1:]).float()
        fine = F.log_softmax(pairs.reshape(-1, K, K), -1)
        joint = (first.unsqueeze(-1) + fine).flatten(1)
        candidates = batch["candidate_sid"]
        ix = K * candidates[..., 0] + candidates[..., 1]
        usable = (candidates >= 0).all(-1) & ~batch["candidate_padding"]
        usable = usable & valid.any(dim=1, keepdim=True)
        scores = joint.gather(1, ix.clamp_min(0))
        # Missing candidates get a neutral shift, including when the slate has no usable SID.
        weights = usable.to(scores.dtype)
        center = (scores * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True).clamp_min(1)
        return base + self.sid_gain * ((scores - center) * weights).to(base.dtype)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def chunk_examples(frame, vectors, books):
    """Convert ragged history to immutable causal input and target pairs."""
    n = len(frame)
    lengths = frame[COLUMNS[0]].list.len().to_numpy()
    row = np.repeat(np.arange(n), lengths)
    start = np.r_[0, np.cumsum(lengths, dtype=np.int64)[:-1]]
    column = np.arange(len(row)) - np.repeat(start, lengths)
    fields = []
    for field in COLUMNS:
        if not np.array_equal(frame[field].list.len().to_numpy(), lengths):
            raise ValueError("History fields have unaligned lengths")
        dense = np.full((n, READ_WIDTH), -1, np.int32)
        dense[row, column] = frame[field].explode().to_numpy()
        fields.append(dense)
    items, indices, category = fields
    if np.any(indices < -1) or np.any(indices >= len(vectors)):
        raise ValueError("Invalid history embedding index")
    if len(row) and ((category[row, column] < 0) | (category[row, column] >= 128)).any():
        raise ValueError("Invalid historical category")
    use = (items > 0) & (indices >= 0)
    unique, inverse = np.unique(indices[use], return_inverse=True)
    levels = encode(vectors[unique], books)
    encoded = np.where(levels[:, 0] >= 0, 1 + K * levels[:, 0] + levels[:, 1], 0)
    codes = np.zeros_like(items, dtype=np.int16)
    codes[use] = encoded[inverse]
    result = {k: [] for k in ("context", "context_cat", "context_item", "target", "target_item",
                              "category", "user", "day", "feed", "cut")}
    for cut in CUTS:
        window = slice(cut + 1, cut + WINDOW + 1)
        ctx = codes[:, window]
        item = items[:, cut]
        active = (codes[:, cut] > 0) & ((ctx > 0).sum(1) >= 2) & ~(items[:, window] == item[:, None]).any(1)
        if not active.any():
            continue
        rows = np.flatnonzero(active)
        result["context"].append(ctx[rows])
        result["context_cat"].append(np.maximum(category[rows, window], 0).astype(np.uint8))
        result["context_item"].append(items[rows, window])
        result["target"].append(codes[rows, cut] - 1)
        result["target_item"].append(item[rows])
        result["category"].append(category[rows, cut].astype(np.uint8))
        result["user"].append(frame["user_id"].to_numpy()[rows])
        result["day"].append(frame["timestamp"].to_numpy()[rows] // 86400)
        result["feed"].append(frame["feed_id"].to_numpy()[rows])
        result["cut"].append(np.full(len(rows), cut, np.uint8))
    return {k: np.concatenate(v) for k, v in result.items()} if result["target"] else None


def paired_donors(data, train):
    """Exchange entire target items reciprocally within category and UTC feed day."""
    donor = np.full(len(train), -1, np.int32)
    rng = np.random.default_rng(PAIR_SEED)
    user = data["user"]
    target = data["target_item"]
    history = data["context_item"]
    strata = data["day"].astype(np.int64) * 128 + data["category"]
    ids = np.flatnonzero(train)
    order = ids[np.argsort(strata[ids], kind="stable")]
    cuts = np.flatnonzero(np.diff(strata[order])) + 1
    for group in np.split(order, cuts):
        pool = group
        for _ in range(12):
            if len(pool) < 2:
                break
            pool = rng.permutation(pool)
            n = len(pool) // 2
            left, right = pool[:n], pool[n:2*n]
            good = ((user[left] != user[right])
                    & ~(history[left] == target[right, None]).any(axis=1)
                    & ~(history[right] == target[left, None]).any(axis=1))
            donor[left[good]], donor[right[good]] = right[good], left[good]
            pool = np.concatenate([left[~good], right[~good], pool[2*n:]])
    ix = np.flatnonzero(donor >= 0)
    other = donor[ix]
    if (not len(ix) or not np.array_equal(donor[other], ix) or (user[ix] == user[other]).any()
            or not (train[ix] & train[other]).all() or not np.array_equal(strata[ix], strata[other])
            or (history[ix] == target[other, None]).any()):
        raise ValueError("Cross-user control failed exact pairing checks")
    return ix, other


def build_corpus(raw_train, assets, directory, *, files=None):
    """Build before worker launch, reading only official training history and feed metadata."""
    root, directory = Path(raw_train), Path(directory)
    files = sorted(map(Path, files)) if files is not None else sorted((root / "impressions").glob("*.parquet"))
    if not files:
        raise ValueError("Missing training impressions")
    source = {"parts": [p.name for p in files],
              "codebook_sha256": hashlib.sha256(b"".join(x.tobytes() for x in assets.books)).hexdigest(),
              "source_code_sha256": sha256(__file__)}
    report_file = directory / "corpus.json"
    array_file = directory / "examples.npz"
    if report_file.is_file():
        existing = json.loads(report_file.read_text())
        if existing["source"] != source or sha256(array_file) != existing["corpus_sha256"]:
            raise ValueError("Stale or corrupt pretraining history cache")
        return existing
    meta = (pl.scan_parquet(files).select("user_id", "feed_id", "timestamp").filter(pl.col("user_id") > 0)
            .sort("timestamp", "feed_id").unique("user_id", keep="first", maintain_order=True)
            .collect())
    selected = meta.select("feed_id")
    vectors = load_vectors(root)
    accumulated = []
    for file in files:
        frame = (pl.scan_parquet(file).join(selected.lazy(), on="feed_id", how="semi")
                 .select("feed_id", "timestamp", "user_id", *[pl.col(k).list.head(READ_WIDTH) for k in COLUMNS])
                 .filter(pl.col(COLUMNS[0]).list.len() >= 3).sort("feed_id").collect())
        if len(frame):
            chunk = chunk_examples(frame, vectors, assets.books)
            if chunk is not None:
                accumulated.append(chunk)
    if not accumulated:
        raise ValueError("No usable production histories")
    data = {k: np.concatenate([c[k] for c in accumulated]) for k in accumulated[0]}
    del accumulated, vectors
    heldout = hashes(data["user"], EVAL_SEED) % 50 == 0
    fit, donor = paired_donors(data, ~heldout)
    hold = np.flatnonzero(heldout)
    if not len(hold):
        raise ValueError("Missing auxiliary held-out users")
    if len(hold) > 16384:
        hold = np.sort(np.random.default_rng(EVAL_SEED).choice(hold, 16384, replace=False))
    directory.mkdir(parents=True, exist_ok=True)
    report = {"source": source, "known_users_considered": len(meta), "raw_examples": len(heldout),
              "fit_examples": len(fit), "fit_users": len(np.unique(data["user"][fit])),
              "unmatched_excluded": int((~heldout).sum()) - len(fit), "heldout_examples": len(hold),
              "heldout_users": len(np.unique(data["user"][hold])),
              "same_code_after_shuffle": float(np.mean(data["target"][fit] == data["target"][donor])),
              "same_item_after_shuffle": float(np.mean(data["target_item"][fit] == data["target_item"][donor])),
              "fit_source_keys_sha256": hashlib.sha256(
                  np.column_stack([data["feed"][fit], data["cut"][fit]]).astype("<i8").tobytes()).hexdigest(),
              "donor_sha256": hashlib.sha256(donor.astype("<i4").tobytes()).hexdigest(),
              "source_feed_timestamp_max": int(meta["timestamp"].max())}
    with TemporaryDirectory(dir=directory) as stage:
        tmp = Path(stage)
        selected_rows = np.r_[fit, hold]
        np.savez(tmp / "examples.npz", context=data["context"][selected_rows],
                 categories=data["context_cat"][selected_rows], target=data["target"][selected_rows],
                 shuffled=data["target"][donor])
        report["corpus_sha256"] = sha256(tmp / "examples.npz")
        (tmp / "corpus.json").write_text(json.dumps(report, indent=2) + "\n")
        os.replace(tmp / "examples.npz", array_file)
        os.replace(tmp / "corpus.json", report_file)
    print(json.dumps({"auxiliary_corpus": report}), flush=True)
    return report


def pretrain_sid(model, directory, arm, *, seed=666, device="cuda", epochs=2, batch_size=1024):
    """Optimize only SID tables, preserving r02 body, click head and zero score gate."""
    if arm not in ("true", "shuffle"):
        raise ValueError(f"Unknown auxiliary arm {arm}")
    directory = Path(directory)
    manifest = json.loads((directory / "corpus.json").read_text())
    arrays = directory / "examples.npz"
    if sha256(arrays) != manifest["corpus_sha256"]:
        raise ValueError("Auxiliary corpus digest mismatch")
    with np.load(arrays, allow_pickle=False) as raw:
        data = {k: torch.from_numpy(raw[k]).to(device) for k in raw.files}
    n = manifest["fit_examples"]
    generator = np.random.default_rng(seed)
    order_hash = hashlib.sha256()
    model.to(device)
    refs = (model.category.first_sid.weight, model.category.full_sid.weight)
    opt = torch.optim.AdamW(refs, lr=.001, weight_decay=.01)
    steps = 0
    total = torch.zeros((), dtype=torch.float64, device=device)

    def losses(ids, label):
        context = model.sid_context(data["context"][ids].long(), data["categories"][ids].long())
        coarse, fine = label // K, label % K
        a, b = model.aux_logits(context, coarse)
        return F.cross_entropy(a.float(), coarse, reduction="none"), F.cross_entropy(b.float(), fine, reduction="none")

    @torch.no_grad()
    def measure():
        sums = torch.zeros(2, dtype=torch.float64, device=device)
        for begin in range(n, len(data["target"]), batch_size):
            ids = slice(begin, begin + batch_size)
            a, b = losses(ids, data["target"][ids].long())
            sums += torch.stack((a.sum(), b.sum()))
        bits = sums / (manifest["heldout_examples"] * math.log(2))
        return {"first": bits[0].item(), "conditional_second": bits[1].item(), "joint": bits.sum().item()}

    before = measure()
    epoch_bits = []
    for _ in range(epochs):
        order = generator.permutation(n)
        order_hash.update(order.astype("<i8").tobytes())
        dev_order = torch.from_numpy(order).to(device)
        previous = total.clone()
        for ids in dev_order.split(batch_size):
            target = data["target"] if arm == "true" else data["shuffled"]
            a, b = losses(ids, target[ids].long())
            loss = (a + b).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refs, 5., error_if_nonfinite=True)
            opt.step()
            total += (a.detach() + b.detach()).sum()
            steps += 1
        epoch_bits.append(float((total - previous) / (n * math.log(2))))
    return {"arm": arm, "seed": seed, "examples": n, "steps": steps, "epochs": epochs,
            "batch_size": batch_size, "order_sha256": order_hash.hexdigest(), "corpus_sha256": manifest["corpus_sha256"],
            "initial_target_bits": before, "final_target_bits": measure(), "fit_bits": epoch_bits}
