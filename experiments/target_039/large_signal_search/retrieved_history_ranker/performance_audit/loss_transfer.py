"""CPU-only coefficient and logit-gradient audit of the two click-label recipes."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import tomllib
from types import SimpleNamespace

import numpy as np
import torch

from .. import train
from ..collab_input import continue_graph
from ...sequential_transducer.data import ROOT


HERE = Path(__file__).resolve().parent
PARTS = [456, 394, 443, 402]  # first four source shards immediately after the original graph pair
REFERENCE = {
    "batch": ("/tmp/avito-graph-hard-loader.py", "1c494ec509b5d67f6a2b115eab2addd09bc8bf5d"),
    "loss": ("/tmp/avito-fall-public-source/hivaze-loss.txt", "c918045c64e6693b28816672c9d2bc856df07c12"),
    "recipe": ("/tmp/avito-graph-hard-label.toml", "15e1b89bd2e6b83d40cdca55d6d5571363f21463"),
}


def source(k):
    path, expected = REFERENCE[k]
    raw = Path(path).read_bytes()
    if hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != expected:
        raise ValueError(f"Unexpected {k} Git blob")
    return raw.decode()


def functions(k, names):
    nodes = [n for n in ast.parse(source(k)).body if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = dict(np=np, torch=torch, Tensor=torch.Tensor, SIZE_STEP=16, PADDING_LOGIT=-1e4)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), REFERENCE[k][0], "exec"), scope)
    return [scope[name] for name in names]


def coefficients(groups, width, production):
    click = np.zeros(len(production), np.float64)
    aux = np.zeros_like(click)
    counts = []
    for ids in groups:
        w = production[ids]
        if w.sum() <= 1e-6 or click[ids].any():
            raise ValueError("Overlapping groups or all-exploration update")
        click[ids] = 1 / width
        aux[ids] = .5 * w / w.sum()
        counts.append(len(ids))
    if not click.all():
        raise ValueError("Missed a feed")
    return click, aux, counts


def summarize(n, k):
    masks = {"all": np.ones(len(k), bool), "short_5_50": n <= 50, "medium_51_119": (50 < n) & (n < 120),
             "long_120plus": n >= 120, "one_label": k == 1, "multiple_labels": k > 1}
    return masks, {m: {"n": int(mask.sum()), "feed_fraction": float(mask.mean()),
                       "click_fraction": float(k[mask].sum()/k.sum()),
                       "target_count_mean": float(k[mask].mean())} for m, mask in masks.items()}


def check_losses(shard, ids, probabilities):
    official_click, official_order = functions("loss", ["listwise_loss", "production_order_loss"])
    n = len(ids)
    width = int(shard.size[ids].max())
    mask = torch.arange(width) < torch.from_numpy(shard.size[ids].astype("i8"))[:, None]
    target = torch.zeros(n, width)
    position = torch.zeros_like(target)
    for j, feed in enumerate(ids):
        sl = slice(*shard.offset[feed:feed+2])
        m = int(shard.size[feed])
        target[j, :m] = torch.tensor(shard.target[sl], dtype=torch.float32)
        position[j, :m] = torch.tensor(shard.pos[sl], dtype=torch.float32)
    g = torch.Generator().manual_seed(31415)
    logits, pos_logits = [torch.randn(n, width, generator=g, requires_grad=True) for _ in range(2)]
    w = torch.tensor(1 - probabilities[ids], dtype=torch.float32)
    batch = SimpleNamespace(device=torch.device("cpu"), candidate_mask=mask, target=target, position=position,
                            domain_mix=torch.stack((w, 1 - w, torch.zeros_like(w)), dim=1))

    class FixedLogits:
        def dense_features(self, unused):
            return None

        def __call__(self, *args, **kwargs):
            return logits, pos_logits

    native, _ = train.train_loss(FixedLogits(), batch, .5, 128. / w.sum())
    native_click, native_aux = torch.autograd.grad(native / 128, (logits, pos_logits))
    ref = official_click(logits, target, mask, 512) + official_order(pos_logits, position, mask, w, 10., .5)
    ref_click, ref_aux = torch.autograd.grad(ref, (logits, pos_logits))
    torch.testing.assert_close(native_click / 4, ref_click, rtol=2e-6, atol=2e-8)
    torch.testing.assert_close(native_aux, ref_aux, rtol=3e-6, atol=2e-8)
    return {"n": n, "click_gradient_max_abs_after_dividing_graph_by_4": float((native_click/4 - ref_click).abs().max()),
            "position_gradient_max_abs_at_equal_batch": float((native_aux - ref_aux).abs().max())}


def run():
    torch.set_num_threads(1)
    np.testing.assert_equal(continue_graph.schedule()[80:84], PARTS)
    cfg = tomllib.loads(source("recipe"))
    official_plan, = functions("batch", ["plan_batches"])
    val_users = np.unique(np.concatenate([np.load(p) for p in sorted((ROOT/"val").glob("*/uid.npy"))]))
    excluded = val_users[val_users > 0]
    sizes, labels, feed_ids, probs, groups = [], [], [], [], []
    grad_checks = []
    count = 0
    for index, part in enumerate(PARTS, 80):
        sh = train.Shard("train", part)
        eligible = np.flatnonzero(~np.isin(sh.uid, excluded))
        rng = np.random.default_rng(1579*42 + index)
        shard_groups = [np.concatenate(x) for x in train.optimizer_batches(train.batches(sh, eligible, 128, rng, True))]
        mapped = np.full(len(sh), -1, "i8")
        mapped[eligible] = count + np.arange(len(eligible))
        groups.extend([mapped[g] for g in shard_groups])
        count += len(eligible)
        caches = list((train.WORK / "exploration").glob(f"{part:03d}-*.npy"))
        if len(caches) != 1:
            raise ValueError(f"Expected a unique cached graph exploration probability for shard {part}")
        probability = np.load(caches[0])
        grad_checks.append(check_losses(sh, shard_groups[0], probability))
        feed_ids.extend(sh.feed[eligible])
        sizes.extend(sh.size[eligible])
        labels.extend(np.add.reduceat(sh.target.astype("i8"), sh.offset[:-1])[eligible])
        probs.extend(probability[eligible])
    sizes, labels, feed_ids, prob = map(np.asarray, (sizes, labels, feed_ids, probs))
    if len(np.unique(feed_ids)) != count or np.min(labels) != 1 or np.any(prob[sizes < 50] != 0):
        raise ValueError("Invalid sampled groups, click labels or exploration mask")
    production = 1 - prob.astype("f8")
    official_groups = official_plan(sizes.astype("i8"), np.arange(count), shuffle=True, rng=np.random.default_rng(42))
    lc, lp, ls = coefficients(groups, 128, production)
    oc, op, os = coefficients(official_groups, 512, production)
    np.testing.assert_array_equal(lc, 4*oc)
    masks, desc = summarize(sizes, labels)
    # At zero logits, every candidate has probability 1/n, so the L1 norm
    # of a complete binary click-label logit-gradient is 2*(1 - k/n).
    uniform = 2 * (1 - labels/sizes)
    for m, mask in masks.items():
        row = desc[m]
        row["click_weight_fraction_both"] = float(lc[mask].sum()/lc.sum())
        row["click_logit_gradient_fraction_at_uniform_both"] = float(np.sum(lc[mask]*uniform[mask])/np.sum(lc*uniform))
        row["graph_pos_weight_fraction"] = float(lp[mask].sum()/lp.sum())
        row["reference_pos_weight_fraction_4_shard_plan"] = float(op[mask].sum()/op.sum())
        row["graph_pos_to_click"] = float(lp[mask].sum()/lc[mask].sum())
        row["reference_pos_to_click_4_shard_plan"] = float(op[mask].sum()/oc[mask].sum())

    val_sizes, val_k = [], []
    for part in train.parts("val"):
        sh = train.Shard("val", part)
        val_sizes.extend(sh.size)
        val_k.extend(np.add.reduceat(sh.target.astype("i8"), sh.offset[:-1]))
    val_sizes, val_k = map(np.asarray, (val_sizes, val_k))
    _, val = summarize(val_sizes, val_k)
    epoch = json.loads((HERE / "epochs.json").read_text())
    n = epoch["ours_eligible"]
    g_steps, ref_steps = epoch["actual_ours_updates_per_epoch"], epoch["original_global_buckets_our_eligible"]
    # A global published batch contains a single rounded width. Its complete
    # production-order mass is 0.5 whenever the group contains production weight.
    # Width intervals ending on bucket boundaries need no estimate of per-feed p.
    bins = np.zeros(20, dtype=np.int64)
    for part in train.parts("train"):
        path = ROOT / "train" / f"{part:03d}"
        all_widths = np.load(path / "size.npy", mmap_mode="r")
        buyers = np.load(path / "uid.npy", mmap_mode="r")
        w = all_widths[~np.isin(buyers, excluded)].astype(np.int64)
        bins += np.bincount((w + 15)//16, minlength=len(bins))
    capacity = np.minimum(512, 32768 // (16 * np.arange(1, len(bins))))
    global_steps = (bins[1:] + capacity - 1) // capacity
    assert int(global_steps.sum()) == ref_steps and int(bins.sum()) == n
    bin_report = {}
    for name, lo, hi in (("5_48",0,3), ("49_128",3,8), ("129plus",8,len(capacity))):
        sample_mask = (sizes > 16*lo) & (sizes <= 16*hi)
        fraction = float(bins[lo+1:hi+1].sum()/n)
        ref_fraction = float(global_steps[lo:hi].sum()/ref_steps)
        bin_report[name] = {
            "all_train_feed_fraction": fraction,
            "validation_feed_fraction": float(np.mean((val_sizes > 16*lo) & (val_sizes <= 16*hi))),
            "published_order_coefficient_fraction_if_nonempty": ref_fraction,
            "published_order_to_click_if_nonempty": (.5 * ref_steps / (n/512)) * ref_fraction/fraction,
            "graph_sample_order_fraction": float(lp[sample_mask].sum()/lp.sum()),
            "graph_sample_order_to_click": float(lp[sample_mask].sum()/lc[sample_mask].sum())}
    return {"train_parts": PARTS, "seed": 42, "local_schedule_shard_indices_zero_based": [80,81,82,83],
            "reference_fixed_commit": "aeb69b77d3c23fc5ce05d126a0899a65fe4e7027",
            "source_git_blobs": {k:v[1] for k,v in REFERENCE.items()}, "reference_transcribed_recipe": cfg,
            "matched_four_shards": {"feeds": count, "classes": desc, "graph_updates": len(ls),
                "reference_updates_on_sample": len(os), "changed_fraction_of_normalized_click_coefficients": 0.,
                "position_weight_distribution_total_variation": float(.5*np.abs(lp/lp.sum()-op/op.sum()).sum()),
                "exploration_probability_source": "graph cache in both arms to isolate packing",
                "loss_gradient_parity_on_real_clicks_and_positions_at_common_random_logits": grad_checks},
            "all_randomized_validation": {"class_population": val, "feeds": len(val_k),
                "unobserved_display_position": True, "position_loss_weight": 0.0},
            "whole_epoch": {"eligible": n, "graph_steps": g_steps, "reference_steps_same_feeds": ref_steps,
                "reference_recipe_steps_its_training_set": 9835,
                "graph_relative_step_count_same_feeds": g_steps/ref_steps,
                "published_global_buckets_on_all_eligible_feeds": bin_report,
                "on_plateau_graph_position_to_click_if_nonempty": .5*g_steps/(n/128),
                "on_plateau_reference_position_to_click_if_nonempty": .5*ref_steps/(n/512),
                "graph_over_reference_position_to_click_if_nonempty": g_steps/(4*ref_steps)},
            "schedule": {"peak_lr_both": .002,"warmup_updates_both": 500,"plateau_until_epoch_fraction": .8,
                "final_lr_floor_as_fraction_of_peak_both": .03,
                "graph_warmup_in_epochs": 500/g_steps,"reference_warmup_in_epochs_on_matched_feeds": 500/ref_steps,
                "graph_cooldown_exploration_replacement_probability": 0.,
                "reference_cooldown_exploration_replacement_probability": cfg["schedule"]["exploration_probability"]}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE / "loss_transfer.json")
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
