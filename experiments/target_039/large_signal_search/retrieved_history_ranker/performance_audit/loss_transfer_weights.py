"""Redistribute only production-order CE weight across the author's padded widths."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


N_BUCKETS = 20  # b=1..19 for competition widths 5..300; bin zero is unused


def width_bucket(size):
    size = np.asarray(size, dtype=np.int64)
    if size.size == 0 or size.min() <= 0 or size.max() > 300:
        raise ValueError("Expected real feeds of width 1..300")
    return (size + 15) // 16


def reference_rates(excluded_buyers, train_root=Path("/tmp/avito-sequential-transducer/train")):
    """Published global batch count per eligible train feed, by width. No targets or validation inputs."""
    excluded = np.asarray(excluded_buyers)
    path = Path(train_root)
    counts = np.zeros(N_BUCKETS, dtype=np.int64)
    for part in range(512):
        folder = path / f"{part:03d}"
        size, uid = [np.load(folder / f"{k}.npy", mmap_mode="r") for k in ("size", "uid")]
        bucket = width_bucket(size[~np.isin(uid, excluded)])
        counts += np.bincount(bucket, minlength=N_BUCKETS)
    capacity = np.minimum(512, 32768//(16*np.arange(1, N_BUCKETS)))
    updates = np.r_[0, (counts[1:] + capacity - 1)//capacity]
    return np.divide(updates, counts, out=np.zeros(N_BUCKETS, dtype="f8"), where=counts > 0)


def shard_factors(size, probability, groups, rates):
    """Return local-feed multipliers and a diagnostic report. Materialize actual groups once.

    In an existing microbatch call train_loss with auxiliary_scale equal to
    (128 / max(sum(1 - p[whole_update]), 1e-6)) * factor[local_microbatch_ids].
    Supply that vector on the batch's device. train_loss applies the original
    production probability and update() still divides all gradients by 128.
    """
    bucket = width_bucket(size)
    p = np.asarray(probability)
    if (p.shape != bucket.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1
            or np.shape(rates) != (N_BUCKETS,)):
        raise ValueError("Expected a valid exploration probability per feed and price per bucket")
    production = 1. - p.astype("f4")
    base = np.zeros(len(p), dtype="f8")
    seen = np.zeros(len(p), dtype=bool)
    each = []
    for group in groups:
        ids = group if isinstance(group, np.ndarray) else np.concatenate(group)
        ids = np.asarray(ids)
        if (not len(ids) or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(p)
                or seen[ids].any() or len(np.unique(ids)) != len(ids)):
            raise ValueError("Missing or repeated local index in optimizer-step plan")
        each.append(ids)
        seen[ids] = True
        mass = float(production[ids].sum())  # preserve trainer's original float32 reduction
        base[ids] = production[ids].astype("f8") / max(mass, 1e-6)
    count = np.bincount(bucket[seen], minlength=N_BUCKETS)
    original = np.bincount(bucket, weights=base, minlength=N_BUCKETS)
    target = count * np.asarray(rates)
    missing = (target > 0) & (original == 0)
    missing_target_fraction = float(target[missing].sum() / max(target.sum(), 1e-20))
    target[missing] = 0.0  # no production mass exists in these shard-local bins
    factor_by_bucket = np.ones(N_BUCKETS, dtype=np.float64)
    if target.sum() > 0:
        target *= original.sum() / target.sum()
        np.divide(target, original, out=factor_by_bucket, where=original > 0)
    elif original.sum() > 0:
        raise ValueError("Positive baseline coefficient but no target bucket has a global rate")
    factor = factor_by_bucket[bucket].astype("f4")
    new = np.bincount(bucket, weights=base*factor, minlength=N_BUCKETS)
    np.testing.assert_allclose(new, target, atol=1e-7, rtol=1e-7)
    step_mass = np.array([float((base[ids] * factor[ids]).sum()) for ids in each])
    receipt = {"eligible_feeds": int(seen.sum()), "optimizer_updates": len(each),
               "original_position_mass": float(original.sum()), "new_position_mass": float(new.sum()),
               "unreachable_target_mass_fraction": missing_target_fraction,
               "old_bucket_mass": original.tolist(), "target_bucket_mass": target.tolist(),
               "new_bucket_mass": new.tolist(), "bucket_multiplier": factor_by_bucket.tolist(),
               "step_new_mass_q0_q10_median_q90_q100": np.quantile(step_mass, [0,.1,.5,.9,1]).tolist()}
    return factor, receipt


def audit():
    # This entry point checks the real unmodified trainer's batch grouping and
    # uses the original eligibility filter supplied to continuation training.
    from .. import train
    from ..collab_input import pair
    from .loss_transfer import PARTS
    import torch

    torch.set_num_threads(1)
    excluded = pair.excluded_buyers()
    price = reference_rates(excluded)
    data = {"definition": "expected share of published width-bucket updates per eligible source feed",
            "global_width_rates": price.tolist(), "parts": {}}
    for seed in (42, 666):
        rows = []
        for j, part in enumerate(PARTS, 80):
            sh = train.Shard("train",part)
            keep = np.flatnonzero(~np.isin(sh.uid, excluded))
            rng = np.random.default_rng(1579*seed+j)
            groups = list(train.optimizer_batches(train.batches(sh,keep,128,rng,True)))
            filenames = list((train.WORK/"exploration").glob(f"{part:03d}-*.npy"))
            if len(filenames) != 1:
                raise ValueError("Expected the graph arm's own uniquely keyed posterior")
            prob = np.load(filenames[0])
            factor, evidence = shard_factors(sh.size,prob,groups,price)
            # Check how the recommended multiplier enters the actual backward
            # call with source clicks and positions within a real optimizer update.
            group = max(groups, key=lambda x: len(np.unique(width_bucket(sh.size[np.concatenate(x)]))))
            ids = np.concatenate(group)
            n = len(ids)
            w = 1. - prob[ids].astype("f4")
            width = int(sh.size[ids].max())
            target = torch.zeros(n, width)
            pos = torch.zeros_like(target)
            for a, i in enumerate(ids):
                sl = slice(*sh.offset[i:i+2])
                target[a,:sh.size[i]] = torch.tensor(sh.target[sl], dtype=torch.float32)
                pos[a,:sh.size[i]] = torch.tensor(sh.pos[sl], dtype=torch.float32)
            cm = torch.arange(width) < torch.tensor(sh.size[ids].astype("i8"))[:,None]
            generator = torch.Generator().manual_seed(31415)
            l, aux_logit = [torch.randn(n,width,generator=generator,requires_grad=True) for _ in range(2)]
            weight = torch.from_numpy(w)
            pieces = []
            batch = SimpleNamespace(device=torch.device("cpu"), target=target, position=pos,
                                    domain_mix=torch.stack((weight,1-weight,torch.zeros_like(weight)),dim=1),
                                    candidate_mask=cm)
            for scales in (torch.ones(n), torch.from_numpy(factor[ids])):
                class Fixed:
                    def dense_features(self, unused): return None
                    def __call__(self, *args, **kwargs): return l, aux_logit
                raw,_ = train.train_loss(Fixed(), batch, .5, (128./max(float(w.sum()),1e-6))*scales)
                pieces.append(torch.autograd.grad(raw/128.,(l,aux_logit)))
            gc, gp = pieces[0]
            tc, tp = pieces[1]
            torch.testing.assert_close(gc,tc,rtol=0,atol=0)
            torch.testing.assert_close(gp * torch.from_numpy(factor[ids])[:,None], tp, rtol=2e-6,atol=2e-8)
            evidence.update({"part": part, "replay_group_rows": n, "replay_group_distinct_buckets":
                              len(np.unique(width_bucket(sh.size[ids]))),
                             "max_click_gradient_change": float((gc-tc).abs().max()),
                             "max_order_gradient_weighting_error": float((gp*torch.from_numpy(factor[ids])[:,None]-tp).abs().max())})
            rows.append(evidence)
        data["parts"][str(seed)]=rows
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=Path(__file__).with_suffix(".json"))
    args = cli.parse_args()
    args.output.write_text(json.dumps(audit(), indent=2, allow_nan=False) + "\n")
