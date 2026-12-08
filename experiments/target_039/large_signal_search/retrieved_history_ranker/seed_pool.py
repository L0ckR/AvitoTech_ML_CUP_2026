"""Equal-weight pooling of independently initialized retrieved-history checkpoints."""
import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from . import evaluate as ev

MODES = ("z", "rank")


def midranks(values, feed, offsets):
    """Ascending within-feed midranks, with identical scores always tied."""
    order = np.lexsort((values, feed))
    sorted_scores = values[order]
    begins = np.r_[0, np.flatnonzero((feed[1:] != feed[:-1]) |
                                     (sorted_scores[1:] != sorted_scores[:-1])) + 1]
    lengths = np.diff(np.r_[begins, len(order)])
    local = np.arange(len(order)) - np.repeat(offsets[:-1], np.diff(offsets))
    out = np.empty(len(order), 'f8')
    out[order] = np.repeat(local[begins] + .5 * (lengths - 1), lengths)
    return out


def member_values(values, feed, offsets, mode):
    if mode == "z":
        return ev.standardized(values, offsets)
    if mode == "rank":
        return midranks(values, feed, offsets)
    raise ValueError(mode)


def resolve_rank_ties(rank_sum, z_sum, feed):
    """Order by mean midrank, then mean standardized margin. Keep ties in both."""
    order = np.lexsort((z_sum, rank_sum, feed))
    f, r, z = feed[order], rank_sum[order], z_sum[order]
    begins = np.r_[0, np.flatnonzero((f[1:] != f[:-1]) | (r[1:] != r[:-1]) |
                                    (z[1:] != z[:-1])) + 1]
    group = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    local = np.arange(len(f)) - np.repeat(group, np.diff(np.r_[group, len(f)]))
    out = np.empty(len(f), "f4")
    out[order] = np.repeat(local[begins], np.diff(np.r_[begins, len(f)]))
    return out


def proof(arms, step, jobs):
    import torch
    if not arms or len(set(arms)) != len(arms) or step < 1:
        raise ValueError("Provide distinct training runs and a positive checkpoint index")
    members = []
    expected = None
    for arm in sorted(arms):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", arm):
            raise ValueError(f"Invalid run name {arm!r}")
        checkpoint = jobs / arm / f"{step}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["index"] != step:
            raise ValueError(f"Wrong checkpoint step for {arm}")
        config = state["config"].copy()
        seed = int(config.pop("seed"))
        plan = config.pop("plan")
        parts = config["parts"]
        if len(plan) != config["epochs"] * parts or step > len(plan):
            raise ValueError(f"Invalid schedule for {arm}")
        source = sorted(plan[:parts])
        if len(set(source)) != parts or any(sorted(plan[i:i+parts]) != source
                                            for i in range(0, len(plan), parts)):
            raise ValueError(f"Incomplete source epochs for {arm}")
        declared = dict(training=config, source_shards=source, step=step,
                        model_shapes={k: list(v.shape) for k, v in state["model"].items()})
        if expected is not None and declared != expected:
            raise ValueError("Different model, source shard universe or training budget across seeds")
        expected = declared
        members.append(dict(arm=arm, seed=seed, checkpoint_sha256=ev.sha(checkpoint)))
    if len({m["seed"] for m in members}) != len(members):
        raise ValueError("Training runs must have distinct initialization seeds")
    return members, expected


def canonical(split):
    if split == "val":
        if ev.sha(ev.DATA) != ev.DATA_SHA:
            raise ValueError("Unexpected validation archive")
        with np.load(ev.DATA) as d:
            ev.validate_groups(d)
            return pl.DataFrame({"feed_id": d["f"], "item_id": d["i"]}), d["off"]
    if split != "test":
        raise ValueError(split)
    keys = pl.read_parquet(ev.TEMPLATE, columns=ev.KEY).sort(ev.KEY)
    if len(keys) != 2_904_806 or keys["feed_id"].n_unique() != 28_595 or keys.is_duplicated().any():
        raise ValueError("Invalid official test keys")
    f = keys["feed_id"].to_numpy()
    return keys, np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1, len(f)]


def publish(frame, path, split, keys):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet") as temp:
        tmp = Path(temp.name)
        if split == "test":
            ev.write_submission(frame, ev.TEMPLATE, tmp)
            template = pl.read_parquet(ev.TEMPLATE)
            result = pl.read_parquet(tmp)
            if result.schema != template.schema or not result.select(ev.KEY).equals(template.select(ev.KEY)):
                raise ValueError("Output does not match the sample schema and key order")
        else:
            frame.write_parquet(tmp, compression="zstd")
        np.testing.assert_array_equal(ev.keyed_scores(tmp, keys), frame["score"].to_numpy())
        try:
            os.link(tmp, path)
        except FileExistsError:
            if ev.sha(tmp) != ev.sha(path):
                raise ValueError(f"Refusing to replace a different pool at {path}") from None


def incremental_ndcg(pooled, scores, keys, offsets, external):
    """Per-feed paired gain over each seed and over a uniformly drawn single seed."""
    judge = ev.official_scorer()
    waves = {}
    with np.load(ev.DATA) as d:
        labels = d["y"]
        for name in (ev.GROUPS if external else ["cal"]):
            mask = np.repeat(d[name], np.diff(offsets))
            f, i = (keys[col].to_numpy()[mask] for col in ev.KEY)
            y = labels[mask]
            current = ev.assess(pooled[mask], f, i, y, judge)
            mean_single = np.zeros(len(current["ndcg"]))
            rows = {}
            for seed, raw in scores.items():
                member = ev.assess(raw[mask], f, i, y, judge)
                mean_single += member["ndcg"]
                rows[seed] = dict(ndcg=member["summary"]["ndcg"],
                                  pool_vs_seed=ev.compare(current, member, y))
            delta = current["ndcg"] - mean_single / len(scores)
            waves[name] = dict(members=rows, pool_ndcg=current["summary"]["ndcg"],
                               delta_to_mean_single=float(delta.mean()),
                               feeds_above_mean_single=int((delta > 1e-12).sum()),
                               feeds_below_mean_single=int((delta < -1e-12).sum()))
    return waves


def run(args):
    members, recipe = proof(args.arms, args.step, args.jobs)
    names = "-".join(str(m["seed"]) for m in members)
    tag = f"pool-{args.label}-{args.mode}-{names}-{args.step}"
    args.output.mkdir(parents=True, exist_ok=True)
    phase = "calibration" if args.split == "val" and not args.external else args.split
    manifest = args.output / f"{tag}-{phase}.json"
    frozen = None
    if args.external:
        frozen = json.loads((args.output / f"{tag}-calibration.json").read_text())
        if frozen["members"] != members or frozen["recipe"] != recipe or frozen["mode"] != args.mode:
            raise ValueError("External evaluation requires the same previously calibrated pool")
    if args.split == "test":
        val = json.loads((args.output / f"{tag}-val.json").read_text())
        if val["members"] != members or val["recipe"] != recipe or val["mode"] != args.mode:
            raise ValueError("Test configuration differs from the scored validation pool")
    keys, offsets = canonical(args.split)
    f = keys["feed_id"].to_numpy()
    total = np.zeros(len(f), "f8")
    z_sum = np.zeros(len(f), "f8") if args.mode == "rank" and len(members)>1 else None
    hashes = {}
    value_hashes = set()
    val_members = {}
    for m in members:
        path = args.predictions / f"{m['arm']}-{args.step}-{args.split}.parquet"
        hashes[m["arm"]] = ev.sha(path)
        values = ev.keyed_scores(path, keys)
        value_hashes.add(hashlib.sha256(values.tobytes()).hexdigest())
        if args.split == "val":
            val_members[m["seed"]] = values
        if len(members) == 1:
            total[:] = values
        else:
            total += member_values(values, f, offsets, args.mode)
            if z_sum is not None:
                z_sum += ev.standardized(values, offsets)
    if len(value_hashes) != len(members):
        raise ValueError("Different seed names have identical aligned predictions")
    pooled = (resolve_rank_ties(total, z_sum, f) if z_sum is not None
              else (total / len(members)).astype("f4"))
    path = args.output / f"{tag}-{args.split}.parquet"
    publish(keys.with_columns(pl.Series("score", pooled)), path, args.split, keys)
    report = dict(mode=args.mode, members=members, recipe=recipe, input_sha256=hashes,
                  rows=len(keys), feeds=len(offsets)-1, output=str(path), output_sha256=ev.sha(path))
    if args.split == "val":
        if frozen and (frozen["input_sha256"] != hashes or frozen["output_sha256"] != report["output_sha256"]):
            raise ValueError("Validation predictions changed after calibration")
        report["metrics"] = ev.score_validation(path, cal_only=not args.external)
        report["vs_members"] = incremental_ndcg(pooled, val_members, keys, offsets, args.external)
        if frozen and report["metrics"]["selected_weight"] != frozen["metrics"]["selected_weight"]:
            raise ValueError("Parent mixture weight changed after calibration")
    elif args.blend_parent:
        if not val["metrics"]["eligible"]:
            raise ValueError("Parent blend has not beaten the parent on both validation waves")
        dst = args.output / f"submission-{tag}-with-parent.parquet"
        report["parent_mix"] = ev.build_test(path, dst, val["metrics"]["selected_weight"])
    ev.write_report(manifest, report)
    print(manifest, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--label", default="retrieved")
    p.add_argument("--mode", choices=MODES, default="z")
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--external", action="store_true", help="Open both external waves of the frozen pool")
    p.add_argument("--blend-parent", action="store_true", help="Emit the previously calibrated parent mix on test")
    p.add_argument("--jobs", type=Path, default=ev.PREDICTIONS.parent)
    p.add_argument("--predictions", type=Path, default=ev.PREDICTIONS)
    p.add_argument("--output", type=Path, default=ev.PREDICTIONS / "pools")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.label):
        p.error("Invalid output label")
    if (args.split == "val" and args.blend_parent) or (args.split == "test" and args.external):
        p.error("Choose --external on validation or --blend-parent on test")
    run(args)


if __name__ == "__main__":
    main()
