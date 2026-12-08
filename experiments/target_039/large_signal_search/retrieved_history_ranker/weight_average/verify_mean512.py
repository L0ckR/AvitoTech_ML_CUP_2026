"""Verify the CPU two-seed SWA512 submission from its immutable saved scores."""
import argparse
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

from .transport.verify_test import EXPECTED_PARENT, EXPECTED_TEMPLATE, KEYS, PARENT, TEMPLATE, WORK, digest, z

HERE = Path(__file__).resolve().parent
ADAPTATION = HERE.parent / "grouped_adaptation"
FT200 = ADAPTATION / "submission-graph200-fullft-temporal.parquet"
FT200_SHA = "2570ff35f58fd69cf5db296898d8483c30dafb5fdcf54faa2aa30174d26b3894"
PROGRESS = HERE / "progress-512.json"
SUBMISSION = HERE / "submission-graph-mean-pool-512.parquet"
RAW = WORK / "window-mean-pool-512-test.parquet"
OUTPUT = HERE / "mean512-test-verified.json"
ROWS, FEEDS = 2_904_806, 28_595


def document(path):
    return json.loads(path.read_text())


def matching(condition, description):
    if not condition:
        raise ValueError(description)


def check_scores(template, official, canonical, path, columns, sample_order):
    df = pl.read_parquet(path)
    matching(df.columns == KEYS + columns and not df.null_count().to_numpy().any(), f"Schema/nulls in {path}")
    matching(all(df.schema[k] == pl.Float32 for k in columns), f"Bad prediction dtype in {path}")
    if sample_order:
        matching(df.schema == template.schema and df.select(KEYS).equals(official), f"Wrong template order in {path}")
        df = df.sort(KEYS)
    matching(df.select(KEYS).cast(canonical.schema).equals(canonical), f"Different canonical keys in {path}")
    values = [df[c].to_numpy() for c in columns]
    matching(all(np.isfinite(v).all() for v in values), f"Nonfinite score in {path}")
    return values


def check_file_bits(label, expected, given):
    diff = expected.view("u4") != given.view("u4")
    if diff.any():
        raise ValueError(f"{label}: {int(diff.sum())} different float32 scores, max delta {np.max(np.abs(expected-given))}")


def score_proof(source, members, raw, final, previous):
    template = pl.read_parquet(TEMPLATE)
    official = template.select(KEYS)
    matching(template.schema == {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
             and len(official) == ROWS and not official.is_duplicated().any(), "Invalid official candidate set")
    canonical = official.sort(KEYS)
    def read(path, columns, sample_order=False):
        return check_scores(template, official, canonical, path, columns, sample_order)
    a, b = read(source, members)
    public, = read(PARENT, ["score"], True)
    previous, = read(previous, ["score"], True)
    actual, = read(final, ["score"], True)
    intermediate, = read(raw, ["score"])
    f = canonical["feed_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(f[:-1] != f[1:]) + 1, len(f)]
    matching(len(starts) - 1 == FEEDS, "Incorrect feed count")
    mix, rebuilt = np.empty_like(a), np.empty_like(a)
    changed = ambiguous_old = ambiguous_new = ambiguous_both = disjoint = 0
    buckets = dict.fromkeys(("1-50", "51-119", "120+"), 0)
    for l, h in zip(starts[:-1], starts[1:], strict=True):
        sl = slice(l, h)
        mix[sl] = .5 * (z(a[sl]) + z(b[sl]))
        rebuilt[sl] = .5 * (z(mix[sl]) + z(public[sl]))
        old_top = previous[sl] == previous[sl].max()
        new_top = actual[sl] == actual[sl].max()
        tied_old, tied_new = old_top.sum() > 1, new_top.sum() > 1
        ambiguous_old += int(tied_old)
        ambiguous_new += int(tied_new)
        ambiguous_both += int(tied_old and tied_new)
        disjoint += int(not np.any(old_top & new_top))
        if np.argmax(old_top) != np.argmax(new_top):
            changed += 1
            buckets["1-50" if h-l <= 50 else "51-119" if h-l < 120 else "120+"] += 1
    check_file_bits("intermediate pool", mix, intermediate)
    check_file_bits("official submission", rebuilt, actual)
    return dict(rows=ROWS, feeds=FEEDS, official_schema_and_order_exact=True, distinct_feed_item_keys=ROWS,
                float32_bit_mismatches={"seed_pool": 0, "submission": 0},
                different_top1=changed, same_top1=FEEDS-changed, changed_fraction=changed/FEEDS,
                different_top1_by_length=buckets, tied_top1={"new": ambiguous_new, "previous": ambiguous_old,
                "both": ambiguous_both}, disjoint_top1_sets=disjoint, tie_break="smallest item_id")


def run():
    from .mean512_lineage import check
    prog = document(PROGRESS)
    receipt = prog["release"]
    matching(prog["end"] == 512 and prog["selected"] == "mean" and prog["eligible"] and prog["weight"] == .5,
             "Changed selected mean-pool configuration")
    matching(Path(receipt["path"]) == SUBMISSION and receipt["rows"] == ROWS and receipt["feeds"] == FEEDS,
             "Bad release receipt")
    receipts = {split: document(WORK / f"512-{split}.json") for split in ("test", "val")}
    files = {s: digest(WORK / f"512-{s}.parquet") for s in receipts}
    for s, note in receipts.items():
        config = note["config"]
        models = ["last42", "mean42", "last666", "mean666"] if s == "val" else ["mean42", "mean666"]
        matching(config["models"] == models and config["window_end"] == 512 and config["split"] == s
                 and config["dtype"] == "bf16" and config["device"] == "cpu" and config["microbatch"] == 64
                 and config["threads"] == 3 and note["sha256"] == files[s], f"Wrong {s} forecast/configuration")
    files.update(public_kernel=digest(PARENT), template=digest(TEMPLATE), ft200=digest(FT200),
                 raw_seed_pool=digest(RAW), submission=digest(SUBMISSION))
    reference = document(HERE / "mean512-vs-public-kernel.json")
    parent_receipt = document(PARENT.parent / "submission.json")
    matching(files["val"] == prog["validation_sha"] == reference["validation_sha"] and
             files["test"] == prog["test_forecast_sha"] and files["submission"] == receipt["sha256"]
             and files["raw_seed_pool"] == receipt["model_sha256"], "Issued model or forecast changed")
    matching(files["public_kernel"] == EXPECTED_PARENT == receipt["parent_sha256"] == reference["reference_test_sha"]
             == parent_receipt["sha256"] and files["template"] == EXPECTED_TEMPLATE == receipt["sample_sha256"]
             == parent_receipt["template_sha256"] and reference["reference_public"] == .3732885861341888,
             "Public kernel or template changed")
    matching(files["ft200"] == FT200_SHA == document(ADAPTATION / "temporal-submission.json")["sha256"]
             == document(ADAPTATION / "temporal-test-verified.json")["files_sha256"]["submission"],
             "Previous temporal FT200 submission changed")
    lineages = {str(seed): check(seed, receipts["val"], receipts["test"]) for seed in (42, 666)}
    result = score_proof(WORK / "512-test.parquet", ["mean42", "mean666"], RAW, SUBMISSION, FT200)
    result.update(step=512, model="CPU BF16 SWA(481..512) for each seed, equal-z 42/666",
                  public_parent_score=reference["reference_public"], public_parent_weight=.5,
                  previous_top1_reference="issued temporal FT200", files_sha256=files, checkpoint_lineages=lineages,
                  test_labels_used=False)
    if OUTPUT.exists():
        matching(document(OUTPUT) == result, "Existing verification result changed")
    else:
        with NamedTemporaryFile(mode="w", dir=HERE, delete=False) as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        Path(f.name).replace(OUTPUT)
    print(json.dumps({k: result[k] for k in ("different_top1", "same_top1", "tied_top1", "files_sha256")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Check both blend roundings on the already released step 200")
    args = p.parse_args()
    if args.smoke:
        print(score_proof(WORK / "200-test-lastpool.parquet", ["last42", "last666"],
                          WORK / "last-pool-200-raw-test.parquet", HERE / "submission-graph-pool-200.parquet", FT200))
    else:
        while args.wait and not (PROGRESS.exists() and SUBMISSION.exists()):
            time.sleep(3)
        run()
