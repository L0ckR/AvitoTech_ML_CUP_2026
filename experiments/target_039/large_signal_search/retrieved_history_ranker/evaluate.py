"""Choose one score-mixture weight on 2,524 early feeds and evaluate complete later slates.

Run as a module from the repository root. The release flag only writes a local
file after the same selected mixture has beaten the current parent on both waves.
"""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from ..model_agreement.library import DATA, KEY, sha
from ..slate_kernel_projection import stage as kernel
from ..target_guided_updates.evaluate import assess, compare, official_scorer

HERE = Path(__file__).resolve().parent
PREDICTIONS = Path("/tmp/avito-retrieved-history-ranker/predictions")
TEMPLATE = Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet")
GRID = (0., 1/32, 1/16, 1/8, 1/4, 3/8, 1/2, 5/8, 3/4, 7/8, 1.)
GROUPS = {"cal": 2524, "early": 2069, "late": 4811}
DATA_SHA = "a570840d44d9100d7aed8c1d5080d269abdf5d186fba2de69662c71f87951f82"
PARENT_SHA = "b0297dba34bca325b4cd0f5dc261e3c5269c0647672f7063c8ee64d89ae768ae"
PUBLIC = 0.3732885861341888
PREVIOUS_PUBLIC = 0.3727161009


def keyed_scores(path, keys):
    frame = pl.read_parquet(path, columns=[*KEY, "score"])
    if frame.null_count().to_numpy().any() or len(frame) != len(keys):
        raise ValueError(f"{path} has missing values or incorrect number of candidates")
    if not all(frame.schema[col].is_integer() for col in KEY) or not frame.schema["score"].is_numeric():
        raise ValueError(f"{path} requires integer keys and numeric scores")
    frame = frame.sort(KEY)
    if not frame.select(KEY).cast(keys.schema).equals(keys):
        raise ValueError(f"{path} keys differ from the complete canonical unique key set")
    raw = frame["score"].to_numpy()
    scores = raw.astype("f4", copy=False)
    if not np.isfinite(scores).all():
        raise ValueError(f"{path} has non-finite float32 predictions")
    if not np.array_equal(raw, scores):
        # Preserve strict comparisons and ties at the standalone endpoint, even
        # when a writer has emitted double precision logits.
        f = keys["feed_id"].to_numpy()
        ix = np.lexsort((raw, f))
        tied_after = (f[ix[1:]] == f[ix[:-1]]) & (scores[ix[1:]] == scores[ix[:-1]])
        if np.any(tied_after & (raw[ix[1:]] != raw[ix[:-1]])):
            raise ValueError(f"{path} loses within-feed order when converted to submission float32")
    return scores


def standardized(scores, offsets):
    v = scores.astype("f8")
    n = np.diff(offsets)
    centered = v - np.repeat(np.add.reduceat(v, offsets[:-1]) / n, n)
    sd = np.sqrt(np.add.reduceat(centered * centered, offsets[:-1]) / n)
    return centered / np.repeat(np.where(sd > 0, sd, 1.), n)


def mixture(parent, model, zparent, zmodel, weight):
    if weight == 0:
        return parent
    if weight == 1:
        return model
    return ((1. - weight) * zparent + weight * zmodel).astype("f4")


def parent_validation(d, receipt):
    fit_file = kernel.HERE / "fit.json"
    if receipt["sha256"] != PARENT_SHA or sha(fit_file) != receipt["fit_sha256"]:
        raise ValueError("The direct pair parent has a different lineage")
    actual_alpha = json.loads((kernel.HERE / "pairs.json").read_text())["protected_pair_weights"]["conditional"]
    if receipt["alpha"] != actual_alpha or actual_alpha != 0.125:
        raise ValueError("The parent pair dose changed")
    old = d["b"]
    # Reconstruct only the released direction from kernel.pairs' frozen inputs.
    fit = json.loads(fit_file.read_text())
    col = len(kernel.COMMON)
    weights = np.array(fit["arms"]["full"]["coef"])
    common = weights[:col] - fit["arms"]["common"]["coef"]
    x = np.load(kernel.WORK / "val.npy", mmap_mode="r")
    signal = np.empty(len(old), dtype="f8")
    for lo in range(0, len(old), 100_000):
        rows = slice(lo, lo + 100_000)
        signal[rows] = x[rows, :col] @ common + x[rows, col:len(weights)] @ weights[col:]
    n = np.diff(d["off"])
    signal -= np.repeat(np.add.reduceat(signal, d["off"][:-1]) / n, n)
    signal *= fit["scales"]["conditional"]
    a, b = np.load(kernel.WORK / "pairs.npy").T
    if np.unique(np.r_[a, b]).size != 2 * len(a) or not np.array_equal(d["f"][a], d["f"][b]):
        raise ValueError("Parent swaps must join disjoint rows of the same feed")
    diff = old[a] - old[b]
    changed = diff * (diff + actual_alpha * (signal[a] - signal[b])) < 0
    parent = old.copy()
    parent[a[changed]], parent[b[changed]] = old[b[changed]], old[a[changed]]
    return parent


def validate_groups(d):
    f, i, off = d["f"], d["i"], d["off"]
    if len(f) != 1_389_971 or len(off) != 14_424 or off[0] != 0 or off[-1] != len(f):
        raise ValueError("Unexpected official validation dimensions")
    if np.any((f[1:] < f[:-1]) | ((f[1:] == f[:-1]) & (i[1:] <= i[:-1]))):
        raise ValueError("Validation keys must be unique and sorted")
    np.testing.assert_array_equal(off[1:-1], np.flatnonzero(f[1:] != f[:-1]) + 1)
    split = np.stack([d[name] for name in GROUPS])
    if split.dtype != bool or split.sum(0).max() > 1:
        raise ValueError("Calibration and external feeds must be disjoint")
    for name, expected in GROUPS.items():
        if d[name].sum() != expected:
            raise ValueError(f"Incorrect {name} size")
    times = d["t"][off[:-1]]
    if not times[d["cal"]].max() < times[d["early"]].min() <= times[d["early"]].max() < times[d["late"]].min():
        raise ValueError("Periods must follow chronological order")


def score_validation(prediction, cal_only=False):
    if sha(DATA) != DATA_SHA:
        raise ValueError("Validation baseline, labels or masks changed")
    with np.load(DATA) as packed:
        d = dict(packed)
    validate_groups(d)
    keys = pl.DataFrame(dict(feed_id=d["f"], item_id=d["i"]))
    raw = keyed_scores(prediction, keys)
    receipt = json.loads((kernel.HERE / "submission.json").read_text())
    parent = parent_validation(d, receipt)
    off = d["off"]
    new_z, old_z = standardized(raw, off), standardized(parent, off)
    masks = {name: np.repeat(d[name], np.diff(off)) for name in GROUPS}
    cal = masks["cal"]
    ff, ii, yy = (d[k][cal] for k in ("f", "i", "y"))
    curve = []
    for w in GRID:
        pred = mixture(parent[cal], raw[cal], old_z[cal], new_z[cal], w)
        curve.append(float(assess(pred, ff, ii, yy)["ndcg"].mean()))
    best = GRID[int(np.argmax(curve))]
    report = dict(parent_file=receipt["file"], parent_sha256=PARENT_SHA, parent_public=PUBLIC,
                  previous_public=PREVIOUS_PUBLIC, validation_sha256=DATA_SHA,
                  input_file=str(prediction), input_sha256=sha(prediction), rows_checked=len(raw),
                  blending="Standardize each member by its feed population SD. Blend in float64 and emit float32. Endpoints return the raw scores.",
                  calibration_objective="Maximize mean full NDCG with pessimistic ties and choose the lowest weight among exact maxima.",
                  parent_pair_alpha=receipt["alpha"], parent_pair_alpha_chosen_on_same_2524_calibration=True,
                  calibration_grid=list(GRID), calibration_full_ndcg=curve, selected_weight=best)
    judge = official_scorer()
    expected_gain = json.loads((kernel.HERE / "release_diagnostic.json").read_text())
    selected = mixture(parent, raw, old_z, new_z, best)
    waves = {}
    for name in (("cal",) if cal_only else GROUPS):
        m = masks[name]
        ff, ii, yy = (d[k][m] for k in ("f", "i", "y"))
        ref = assess(parent[m], ff, ii, yy, judge)
        prv = assess(d["b"][m], ff, ii, yy)
        single = assess(raw[m], ff, ii, yy, judge)
        evaluated = ref if best == 0 else single if best == 1 else assess(selected[m], ff, ii, yy, judge)
        detail = compare(evaluated, ref, yy)
        direct_delta = float((ref["ndcg"] - prv["ndcg"]).mean())
        if name in ("early", "late"):
            np.testing.assert_allclose(direct_delta, expected_gain[name]["gain"], rtol=0, atol=1e-12)
        waves[name] = dict(feeds=GROUPS[name], rows=len(yy), positives=int(yy.sum()),
                           previous_ndcg=float(prv["ndcg"].mean()), parent_ndcg=ref["summary"]["ndcg"],
                           parent_vs_previous_delta=direct_delta, standalone_ndcg=single["summary"]["ndcg"],
                           selected_ndcg=evaluated["summary"]["ndcg"], selected_vs_parent=detail,
                           standalone_vs_parent=compare(single, ref, yy))
    np.testing.assert_allclose([waves["cal"]["parent_ndcg"], waves["cal"]["standalone_ndcg"],
                                waves["cal"]["selected_ndcg"]], [curve[0], curve[-1], max(curve)],
                               rtol=0, atol=1e-12)
    report["waves"] = waves
    report["eligible"] = None if cal_only else bool(best > 0 and all(
        waves[name]["selected_vs_parent"]["delta"] > 0 for name in ("early", "late")))
    return report


def build_test(prediction, path, weight):
    receipt = json.loads((kernel.HERE / "submission.json").read_text())
    submitted = kernel.HERE / receipt["file"]
    if sha(submitted) != PARENT_SHA or sha(TEMPLATE) != receipt["template_sha256"]:
        raise ValueError("Parent submission or official sample has changed")
    template = pl.read_parquet(TEMPLATE)
    actual = pl.read_parquet(submitted)
    keys = template.select(KEY)
    if len(keys) != 2_904_806 or keys["feed_id"].n_unique() != 28_595 or keys.is_duplicated().any():
        raise ValueError("Invalid sample size, slate count or duplicate keys")
    if actual.schema != template.schema or not actual.select(KEY).equals(keys):
        raise ValueError("Parent differs from sample schema or order")
    canon = actual.sort(KEY)
    raw = keyed_scores(prediction, canon.select(KEY))
    parent = canon["score"].to_numpy()
    f = canon["feed_id"].to_numpy()
    off = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1, len(f)]
    score = mixture(parent, raw, standardized(parent, off), standardized(raw, off), weight)
    frame = canon.with_columns(pl.Series("score", score))
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet") as temp:
        temp_path = Path(temp.name)
        write_submission(frame, TEMPLATE, temp_path)
        result = pl.read_parquet(temp_path)
        if result.schema != template.schema or not result.select(KEY).equals(keys):
            raise ValueError("Output schema or order differs from the official sample")
        np.testing.assert_array_equal(result.sort(KEY)["score"].to_numpy().view("u4"), score.view("u4"))
        # Link rather than move an open NamedTemporaryFile, and publish atomically.
        try:
            os.link(temp_path, path)
        except FileExistsError:
            if sha(temp_path) != sha(path):
                raise ValueError(f"Different release already exists at {path}; use a distinct arm or step")
    return dict(path=str(path), sha256=sha(path), model_sha256=sha(prediction), rows=len(keys),
                feeds=len(off)-1, sample_sha256=receipt["template_sha256"], parent_sha256=PARENT_SHA)


def write_report(out, report):
    with tempfile.NamedTemporaryFile("w", dir=out.parent, suffix=".json", delete=False) as temp:
        json.dump(report, temp, indent=2, allow_nan=False)
        temp.write("\n")
    Path(temp.name).replace(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", required=True)
    cli.add_argument("--step", required=True)
    cli.add_argument("--predictions", type=Path, default=PREDICTIONS)
    cli.add_argument("--output", type=Path, default=HERE)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--calibration-only", action="store_true")
    group.add_argument("--release", action="store_true")
    args = cli.parse_args()
    if not all(re.fullmatch(r"[a-zA-Z0-9_.-]+", x) for x in (args.arm, args.step)):
        cli.error("Arm and step must be filename components")
    tag = f"{args.arm}-{args.step}"
    report = score_validation(args.predictions / f"{tag}-val.parquet", args.calibration_only)
    args.output.mkdir(exist_ok=True, parents=True)
    suffix = "calibration" if args.calibration_only else "metrics"
    out = args.output / f"{tag}-{suffix}.json"
    write_report(out, report)
    if args.release and report["eligible"]:
        dst = args.output / f"submission-retrieved-history-{tag}.parquet"
        report["release"] = build_test(args.predictions / f"{tag}-test.parquet", dst, report["selected_weight"])
        write_report(out, report)
    print(out, "weight", report["selected_weight"], "eligible", report["eligible"], flush=True)
    for name, row in report["waves"].items():
        print(name, row["parent_ndcg"], row["standalone_ndcg"], row["selected_vs_parent"]["delta"])


if __name__ == "__main__":
    main()
