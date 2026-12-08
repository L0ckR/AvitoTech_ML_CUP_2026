"""Independently rebuild step 200 from the two CPU source logits in official test order."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parent
WORK = Path("/tmp/avito-retrieved-history-ranker/weight-average")
TEMPLATE = Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet")
PARENT = WEIGHTS.parents[1] / "slate_kernel_projection/submission-covisits-kernel-conditional-pairs.parquet"
PREVIOUS = WEIGHTS.parent / "collab_input/submission-cross-buyer-graph42-128.parquet"
EXPECTED_TEMPLATE = "7837aabc8084c244c30c3da6ed28fdd666fda5ea6ae19075c00bb4204de7b53c"
EXPECTED_PARENT = "b0297dba34bca325b4cd0f5dc261e3c5269c0647672f7063c8ee64d89ae768ae"
EXPECTED_PREVIOUS = "01e46aefdfe3ac9a4b08f47def1eba6e22f50cd6148530d917e4248aebee1c8c"
KEYS = ["feed_id", "item_id"]


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def z(values):
    values = values.astype("f8", copy=False)
    centered = values-values.mean()
    sd = np.sqrt(np.mean(centered**2))
    return centered/sd if sd else centered


def main():
    endpoint = json.loads((WEIGHTS/"endpoint-200.json").read_text())
    release = endpoint["release"]
    actual = Path(release["path"])
    source = WORK/"200-test-lastpool.parquet"
    raw_pool = WORK/"last-pool-200-raw-test.parquet"
    provenance = json.loads(source.with_suffix(".json").read_text())
    files = dict(template=digest(TEMPLATE),parent=digest(PARENT),previous=digest(PREVIOUS),
                 cpu_source=digest(source),intermediate_pool=digest(raw_pool),submission=digest(actual))
    if (files["template"] != EXPECTED_TEMPLATE or release["sample_sha256"] != EXPECTED_TEMPLATE
            or files["parent"] != EXPECTED_PARENT or release["parent_sha256"] != EXPECTED_PARENT
            or files["previous"] != EXPECTED_PREVIOUS or endpoint["reference_sha"] != EXPECTED_PREVIOUS
            or files["submission"] != release["sha256"] or files["cpu_source"] != endpoint["test_forecast_sha"]
            or files["cpu_source"] != provenance["sha256"] or files["intermediate_pool"] != release["model_sha256"]
            or endpoint["member"] != "pool" or endpoint["weight"] != .5 or not endpoint["eligible"]):
        raise ValueError("Source lineage, release hash or endpoint selection differs")
    config = provenance["config"]
    if (config["models"] != ["last42","last666"] or config["device"] != "cpu" or config["split"] != "test"
            or config["window_end"] != 200 or config["dtype"] != "bf16"):
        raise ValueError("Expected the final two CPU step-200 models")
    members = {str(s):digest(WORK/f"seed-{s}/0200.pt") for s in (42,666)}
    if any(config["sources"][s][-1] != v for s,v in members.items()):
        raise ValueError("CPU forecast uses another terminal checkpoint")
    template = pl.read_parquet(TEMPLATE)
    expected_keys = template.select(KEYS)
    if len(expected_keys) != 2904806 or expected_keys.is_duplicated().any():
        raise ValueError("Malformed official candidate set")
    canonical = expected_keys.sort(KEYS)

    def read(path, columns, ordered=False):
        frame = pl.read_parquet(path)
        if frame.columns != [*KEYS,*columns] or frame.null_count().to_numpy().any():
            raise ValueError(f"Wrong schema or nulls in {path.name}")
        if any(frame.schema[k] != pl.Float32 for k in columns):
            raise ValueError(f"{path.name} logits are not float32")
        if ordered and (frame.schema != template.schema or not frame.select(KEYS).equals(expected_keys)):
            raise ValueError(f"{path.name} differs from sample schema/order")
        sorted_rows = frame.sort(KEYS)
        if not sorted_rows.select(KEYS).cast(canonical.schema).equals(canonical):
            raise ValueError(f"{path.name} has different or repeated feed/item keys")
        arrays = [sorted_rows[c].to_numpy() for c in columns]
        if not all(np.isfinite(v).all() for v in arrays):
            raise ValueError("Nonfinite values")
        return arrays

    first, second = read(source,["last42","last666"])
    parent, = read(PARENT,["score"],ordered=True)
    previous, = read(PREVIOUS,["score"],ordered=True)
    selected, = read(actual,["score"],ordered=True)
    saved_pool, = read(raw_pool,["score"])
    f, i = (canonical[k].to_numpy() for k in KEYS)
    bounds = np.r_[0, 1+np.flatnonzero(f[1:]!=f[:-1]), len(f)]
    if len(bounds)-1 != 28595 or release["feeds"] != 28595 or release["rows"] != len(f):
        raise ValueError("Incorrect official sizes")
    rebuilt = np.empty_like(parent)
    pooled = np.empty_like(parent)
    changed = tied_new = tied_prev = 0
    change_buckets = [0,0,0]
    for lo, hi in zip(bounds[:-1],bounds[1:],strict=True):
        idx = slice(lo,hi)
        pooled[idx] = (z(first[idx])+z(second[idx]))/2
        rebuilt[idx] = (z(pooled[idx])+z(parent[idx]))/2
        best = int(np.argmax(rebuilt[idx]))+lo
        old_best = int(np.argmax(previous[idx]))+lo
        tied_new += np.count_nonzero(rebuilt[idx]==rebuilt[best])>1
        tied_prev += np.count_nonzero(previous[idx]==previous[old_best])>1
        if i[best] != i[old_best]:
            changed += 1
            change_buckets[int(hi-lo>50)+int(hi-lo>=120)] += 1
    for label, expected, found in (("member pool",pooled,saved_pool),("submission",rebuilt,selected)):
        bad = expected.view("u4") != found.view("u4")
        if bad.any():
            raise ValueError(f"{label}: {int(bad.sum())} different float32 bit patterns, max abs delta {np.abs(expected-found).max()}")
    report = dict(step=200, model="last42/last666", members_sha256=members, files_sha256=files, rows=len(f), feeds=len(bounds)-1,
                  sample_schema_keys_and_order_exact=True, pool_float32_mismatches=0, release_float32_mismatches=0,
                  changed_top1_vs_cpu42_128=int(changed), unchanged_top1_vs_cpu42_128=len(bounds)-1-int(changed),
                  changed_fraction=changed/(len(bounds)-1), changed_top1_by_length_le50_51to119_ge120=change_buckets,
                  new_feeds_with_tied_top1=int(tied_new), previous_feeds_with_tied_top1=int(tied_prev),
                  tie_break="smaller item_id",test_labels_used=False)
    path = HERE/"step-200-test-verified.json"
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError("The released file or verification result changed")
    if not path.exists():
        with NamedTemporaryFile(mode="w",dir=HERE,delete=False) as tmp:
            json.dump(report,tmp,indent=2)
            tmp.write("\n")
        Path(tmp.name).replace(path)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
