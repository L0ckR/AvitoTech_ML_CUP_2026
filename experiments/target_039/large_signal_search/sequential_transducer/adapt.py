"""Fit on 5,006 earlier randomized slates, then export complete deterministic keyed scores."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch

from . import data
from .batches import GPUBlock
from .model import Ranker, inputs
from neural_train import FIT_END, TUNE_END
from neural_model import ranking_loss
from ..paired_response_transfer.audit.check import CACHE as PRIOR

HERE = Path(__file__).resolve().parent
KEYS = ["feed_id", "item_id"]
EPOCHS = 5
BATCH = 64
ARMS = ("hstu", "softmax", "hstu_noaux")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoded(a):
    return hashlib.sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()


def atomic_json(path, items):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(items, indent=2) + "\n")
    tmp.replace(path)


class Combined:
    """One continuous feed and candidate offset space over all official val/test pieces."""

    def __init__(self, split):
        src = [data.Shard(split, i) for i in data.parts(split)]
        if len(src) != 64:
            raise ValueError(f"Incomplete {split} shards")
        for name in (
            "feed",
            "uid",
            "timestamp",
            "size",
            "hlen",
            "user",
            "iid",
            "x",
            "rank2",
            *GPUBlock.histories,
            *GPUBlock.candidates,
        ):
            setattr(self, name, np.concatenate([getattr(s, name) for s in src]))
        self.offset = np.r_[np.int32(0), self.size.cumsum(dtype="i4")]
        assert len(np.unique(self.feed)) == len(self.feed) and self.offset[-1] == len(
            self.iid
        )
        labels = {} if split == "test" else {"target": self.target}
        self.keys = pl.DataFrame(
            dict(feed_id=np.repeat(self.feed, self.size), item_id=self.iid, **labels)
        )
        self.sorted_keys = self.keys.sort(KEYS)
        if split == "val":
            truth = (
                pl.scan_parquet(str(data.RAW[split] / "impressions/*.parquet"))
                .select(*KEYS, "target")
                .explode("item_id", "target")
                .sort(KEYS)
                .collect()
            )
        else:
            truth = pl.read_parquet(
                data.RAW[split] / "sample_submission.parquet", columns=KEYS
            ).sort(KEYS)
        assert self.sorted_keys.cast(truth.schema).equals(truth) and self.keys.select(
            pl.struct(KEYS).n_unique()
        ).item() == len(self.iid)

    def __len__(self):
        return len(self.feed)


def split_rosters(d):
    t, u = d.timestamp, d.uid
    outer = t > FIT_END
    allowed = (~outer) & ~((u > 0) & np.isin(u, np.unique(u[outer])))
    cut = int(np.sort(t[allowed])[allowed.sum() * 2 // 3])
    cal = allowed & (t >= cut)
    fit = allowed & (t < cut) & ~((u > 0) & np.isin(u, u[cal]))
    early = outer & (t <= TUNE_END)
    late = t > TUNE_END
    assert tuple(int(x.sum()) for x in (fit, cal, early, late)) == (
        5006,
        2524,
        2069,
        4811,
    )
    with np.load(PRIOR / "prep.npz") as z:
        np.testing.assert_array_equal(z["f"], d.sorted_keys["feed_id"].to_numpy())
        np.testing.assert_array_equal(z["i"], d.sorted_keys["item_id"].to_numpy())
        np.testing.assert_array_equal(z["y"], d.sorted_keys["target"].to_numpy())
        expected = d.sorted_keys["feed_id"].to_numpy()
        np.testing.assert_array_equal(z["prior"], np.isin(expected, d.feed[cal]))
    assert t[fit].max() < t[cal].min() and t[cal].max() < t[outer].min()
    for a, b in [(fit, cal), (fit, outer), (cal, outer)]:
        assert (
            not np.intersect1d(d.feed[a], d.feed[b]).size
            and not np.intersect1d(u[a & (u > 0)], u[b & (u > 0)]).size
        )

    def card(sel):
        return dict(
            feeds=int(sel.sum()),
            candidates=int(d.size[sel].sum()),
            positives=int(
                np.add.reduceat(d.target, d.offset[:-1], dtype="i4")[sel].sum()
            ),
            first_timestamp=int(t[sel].min()),
            last_timestamp=int(t[sel].max()),
            identified_buyers=int(np.unique(u[sel & (u > 0)]).size),
            feed_ids_sha256=encoded(np.sort(d.feed[sel])),
        )

    return np.flatnonzero(fit), {
        k: card(v)
        for k, v in [
            ("fit", fit),
            ("calibration", cal),
            ("early", early),
            ("late", late),
        ]
    }


def schedule(d, fit, seed):
    out = []
    target = {int(k) for k in fit}
    for epoch in range(EPOCHS):
        rng = np.random.default_rng(seed + 649973 * epoch)
        shuffled = rng.permutation(fit)
        # Randomize within narrow length ranges and build full batches globally.
        stratified = shuffled[np.argsort(d.size[shuffled] // 16, kind="stable")]
        batches = [stratified[k : k + BATCH] for k in range(0, len(fit), BATCH)]
        batches = [batches[k] for k in rng.permutation(len(batches))]
        assert (
            len(batches) == 79
            and len(np.concatenate(batches)) == len(fit)
            and set(np.concatenate(batches)) == target
        )
        out.append(batches)
    return out


def learning_rate(step, steps):
    return 1e-4 * (0.2 + 0.8 * (1 + math.cos(math.pi * step / (steps - 1))) / 2)


def make_batch(block, ids, bank):
    batch = block.batch(ids)
    # Remove both production position fields before feature extraction.
    del batch["pos"], batch["pos_cell"]
    return inputs(batch, bank), batch["target"], batch["pad"]


@torch.inference_mode()
def export(model, d, block, bank, device, path):
    model.eval()
    logits = np.full(len(d.iid), np.nan, "f4")
    sorted_ids = np.lexsort((d.size, d.hlen.astype("i4") // 32, d.size // 16))
    for step in range(0, len(d), BATCH):
        ids = sorted_ids[step : step + BATCH]
        with torch.autocast(device.type, dtype=torch.bfloat16):
            feat, _, mask = make_batch(block, ids, bank)
            s, _ = model(feat, auxiliary=False)
        assert (~mask).sum().item() == d.size[ids].sum()
        raw = np.concatenate([np.arange(d.offset[k], d.offset[k + 1]) for k in ids])
        logits[raw] = s[~mask].float().cpu().numpy()
    assert np.isfinite(logits).all()
    frame = d.keys.with_columns(pl.Series("score", logits)).sort(KEYS)
    assert frame.drop("score").equals(d.sorted_keys)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    frame.write_parquet(tmp, compression="zstd")
    tmp.replace(path)
    back = pl.read_parquet(path)
    assert frame.equals(back)
    return dict(path=str(path), sha256=digest(path), rows=len(frame), feeds=len(d))


def train(model, d, block, bank, device, orders, seed):
    model.train()
    frozen = {"position.weight", "edge.weight"}
    named = dict(model.named_parameters())
    assert frozen.issubset(named)
    old = {k: v.detach().cpu().clone() for k, v in named.items()}
    for k, p in named.items():
        p.requires_grad_(k not in frozen)
    opt = torch.optim.AdamW(
        [p for p in named.values() if p.requires_grad], lr=1e-4, weight_decay=0.01
    )
    nsteps = sum(map(len, orders))
    step = 0
    means = []
    dropout = []
    begin = time.monotonic()
    for epoch, groups in enumerate(orders):
        loss_mass = 0.0
        visits = 0
        for ids in groups:
            lr = learning_rate(step, nsteps)
            opt.param_groups[0]["lr"] = lr
            drop = 81531191 + seed * 100000 + step
            torch.manual_seed(drop)
            dropout.append(drop)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                feat, y, pad = make_batch(block, ids, bank)
                scor, _ = model(feat, auxiliary=False)
                loss = ranking_loss(scor, y, pad, "listnet")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                opt.param_groups[0]["params"], 1.0, error_if_nonfinite=True
            )
            opt.step()
            visits += len(ids)
            loss_mass += float(loss.detach()) * len(ids)
            step += 1
        assert visits == 5006
        means.append(loss_mass / visits)
        print("adapt epoch", epoch + 1, "visits", visits, "loss", means[-1], flush=True)
    assert step == 395
    no_updates = [k for k, v in named.items() if torch.equal(old[k], v.detach().cpu())]
    assert set(no_updates) == frozen | {
        k for k in named if k.startswith(("hist_key.", "hist_query."))
    }
    return dict(
        epochs=EPOCHS,
        steps=step,
        batch_size=BATCH,
        visits=5006 * EPOCHS,
        mean_listnet_by_epoch=means,
        optimizer="AdamW",
        weight_decay=0.01,
        clip=1.0,
        lr_first=learning_rate(0, nsteps),
        lr_last=learning_rate(nsteps - 1, nsteps),
        elapsed_seconds=time.monotonic() - begin,
        frozen_production_parameters=sorted(frozen),
        unused_auxiliary_only_parameters=sorted(set(no_updates) - frozen),
        changed_parameter_tensors=len(named) - len(no_updates),
        epoch_schedule_sha256=[encoded(d.feed[np.concatenate(e)]) for e in orders],
        dropout_seeds_sha256=encoded(dropout),
    )


def paths(shards, arm, seed):
    w = data.ROOT / "weights" / str(shards)
    pred = (
        data.ROOT / "predictions"
        if shards == 512
        else data.ROOT / "predictions" / str(shards)
    )
    return w, pred, f"{arm}-{seed}"


def adapt_and_score(shards, arms, seed, device):
    d = Combined("val")
    fit, splits = split_rosters(d)
    orders = schedule(d, fit, seed)
    block = GPUBlock(d, device)
    bank = torch.tensor(data.vectors("val"), device=device)
    for arm in arms:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        w, p, tag = paths(shards, arm, seed)
        src = w / (tag + "-source.pt")
        state = torch.load(src, weights_only=True, map_location="cpu")
        m = Ranker(arm).to(device)
        m.load_state_dict(state, strict=True)
        report = dict(
            arm=arm,
            seed=seed,
            production_shards=shards,
            source_sha256=digest(src),
            groups=splits,
            zero_known_buyer_overlap_fit_cal_and_external=True,
            device=str(device),
        )
        report["source_validation"] = export(
            m, d, block, bank, device, p / (tag + "-source.parquet")
        )
        report["training"] = train(m, d, block, bank, device, orders, seed)
        adapted = w / (tag + "-adapt.pt")
        temp = adapted.with_suffix(".partial")
        torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, temp)
        temp.replace(adapted)
        report["adapted_sha256"] = digest(adapted)
        report["adapt_validation"] = export(
            m, d, block, bank, device, p / (tag + "-adapt.parquet")
        )
        if device.type == "cuda":
            report["process_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            report["process_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        atomic_json(HERE / f"adapt-{shards}-{tag}.json", report)
        del m
    if len(arms) > 1:
        reports = [
            json.loads((HERE / f"adapt-{shards}-{a}-{seed}.json").read_text())
            for a in arms
        ]
        assert len({r["training"]["dropout_seeds_sha256"] for r in reports}) == 1
        assert all(
            r["training"]["epoch_schedule_sha256"]
            == reports[0]["training"]["epoch_schedule_sha256"]
            for r in reports
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    adapt_and_score(args.shards, args.arms, args.seed, torch.device(args.device))


if __name__ == "__main__":
    main()
