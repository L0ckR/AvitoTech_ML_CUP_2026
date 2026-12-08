"""Independently reconstruct the temporal release from four CPU forecasts and the public parent."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

from ..weight_average.transport import verify_test as evidence


HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-retrieved-history-ranker/grouped-adaptation")
NATIVE = Path("/tmp/avito-sequential-transducer/test")
ISSUED = "6aa75ab66ca63fda80141421630e49574da26c446095021bb53d87ac7d5ef429"
FIT = "033ccbb768c19904356bea05d03247bc4c3e0227b41756156d5a2fa0eef22285"
SCALER = "28a584374b823338571c88da611e84428edef6cc85415ed2a345e7405759d383"


def sha(path, wanted):
    found = evidence.digest(path)
    if wanted != found:
        raise ValueError(f"Expected {wanted}, found {found} for {path}")
    return found


def verify():
    receipt = json.loads((HERE / "temporal-submission.json").read_text())
    validation = json.loads((HERE / "temporal.json").read_text())
    prior = json.loads((evidence.HERE / "step-200-test-verified.json").read_text())
    native_inputs = json.loads((HERE / "inputs-test.json").read_text())
    inputs_hash = evidence.digest(HERE / "inputs-test.json")
    root, keys = evidence.TEMPLATE.parent, evidence.KEYS
    submitted = HERE / "submission-graph200-fullft-temporal.parquet"
    if (Path(receipt["path"]) != submitted or validation["reference_submission_sha"] != ISSUED or
            not validation["eligible"] or min(x["delta"] for x in validation["waves"].values()) <= 0 or
            (validation["graph_side_ft_share"], validation["outer_parent_share"]) != (.5, .5) or
            receipt["sample_sha256"] != evidence.EXPECTED_TEMPLATE or receipt["parent_sha256"] != evidence.EXPECTED_PARENT):
        raise ValueError("Release recipe, chronological validation or declared lineage changed")
    hashes = dict(submission=sha(submitted, receipt["sha256"]), template=sha(evidence.TEMPLATE, evidence.EXPECTED_TEMPLATE),
                  public_parent=sha(evidence.PARENT, evidence.EXPECTED_PARENT), validation=sha(HERE / "temporal.json", receipt["validation_sha"]),
                  inputs_test=inputs_hash)
    template = pl.read_parquet(evidence.TEMPLATE)
    expected = template.select(keys)
    canonical = expected.sort(keys)
    if len(expected) != 2_904_806 or expected["feed_id"].n_unique() != 28_595 or expected.is_duplicated().any():
        raise ValueError("Incorrect official test coordinates")
    parts = sorted((root / "impressions").glob("*.parquet"))
    if len(parts) != len(native_inputs["parts"]) or len(parts) != 64:
        raise ValueError("Incomplete raw test shards")
    native = []
    for number, file in enumerate(parts):
        official = pl.read_parquet(file, columns=keys).explode("item_id")
        path = NATIVE / f"{number:03d}"
        feeds, sizes, items = (np.load(path / f"{s}.npy", allow_pickle=False) for s in ("feed", "size", "iid"))
        block = pl.DataFrame(dict(feed_id=np.repeat(feeds, sizes), item_id=items))
        if not block.cast(official.schema).equals(official):
            raise ValueError(f"The native and raw candidate order differs on test shard {number}")
        native.append(block)
    if not pl.concat(native).sort(keys).cast(canonical.schema).equals(canonical):
        raise ValueError("The official template and native full menus differ")

    def data(path, columns, as_submitted=False):
        frame = pl.read_parquet(path)
        if frame.columns != [*keys, *columns] or frame.null_count().to_numpy().any():
            raise ValueError(f"Unexpected columns or nulls in {path}")
        if as_submitted and (frame.schema != template.schema or not frame.select(keys).equals(expected)):
            raise ValueError(f"Submission schema or original template order changed for {path}")
        frame = frame.sort(keys)
        if not frame.select(keys).cast(canonical.schema).equals(canonical):
            raise ValueError(f"Candidate coordinates differ from the template for {path}")
        vectors = [frame[k].to_numpy() for k in columns]
        if not all(x.dtype == np.float32 and np.isfinite(x).all() for x in vectors):
            raise ValueError(f"Nonfinite or non-Float32 scores in {path}")
        return vectors

    source = evidence.WORK / "200-test-lastpool.parquet"
    hashes["source_logits"] = sha(source, prior["files_sha256"]["cpu_source"])
    hashes["issued200"] = sha(evidence.WEIGHTS / "submission-graph-pool-200.parquet", ISSUED)
    current, = data(submitted, ["score"], True)
    incumbent, = data(evidence.WEIGHTS / "submission-graph-pool-200.parquet", ["score"], True)
    parent, = data(evidence.PARENT, ["score"], True)
    first, second = data(source, ["last42", "last666"])
    adjusted = {}
    for seed in (42, 666):
        test = WORK / "temporal" / f"{seed}-test.parquet"
        val = WORK / "temporal" / f"{seed}-val.parquet"
        tc, vc = (json.loads(p.with_suffix(".json").read_text()) for p in (test, val))
        if (tc["seed"] != seed or tc["split"] != "test" or tc["fold"] != -1 or tc["fit_sha"] != FIT
                or tc["scale_sha"] != SCALER or tc["source_stage"] != 200 or tc["scale_sha"] != vc["scale_sha"]
                or tc["weights_sha"] != vc["weights_sha"] or tc["device"] != "cpu"
                or tc["source"] != prior["members_sha256"][str(seed)] or tc["prediction_inputs_sha"] != inputs_hash
                or tc["sha"] != receipt["inputs"][str(test)] or vc["sha"] != validation["inputs"][str(val)]):
            raise ValueError(f"Mismatch between temporal training, validation and test lineage for {seed}")
        hashes[f"test_logits_{seed}"] = sha(test, tc["sha"])
        hashes[f"weights_{seed}"] = sha(test.parent / f"adapted-{seed}.pt", tc["weights_sha"])
        adjusted[seed], = data(test, ["score"])
    graph = WORK / "temporal-test-neural.parquet"
    hashes["prepared_graph"] = sha(graph, receipt["model_sha256"])
    published_graph, = data(graph, ["score"])
    ids = canonical["feed_id"].to_numpy()
    bounds = np.r_[0, 1 + np.flatnonzero(ids[1:] != ids[:-1]), len(ids)]
    top1_changed, ties_new, ties_old = [], 0, 0
    mismatches = dict(issued200=0, prepared_graph=0, submission=0)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        ix = slice(lo, hi)
        def half(a, b):
            return ((evidence.z(a) + evidence.z(b)) * .5).astype("f4")
        pre = half(first[ix], second[ix])
        post = half(adjusted[42][ix], adjusted[666][ix])
        combined = half(pre, post)
        restored = half(parent[ix], combined)
        old = half(parent[ix], pre)
        for k, a, b in (("issued200", old, incumbent[ix]), ("prepared_graph", combined, published_graph[ix]),
                        ("submission", restored, current[ix])):
            mismatches[k] += int(np.count_nonzero(a.view("u4") != b.view("u4")))
        top1_changed.append(np.argmax(current[ix]) != np.argmax(incumbent[ix]))
        ties_new += int((current[ix] == current[ix].max()).sum() > 1)
        ties_old += int((incumbent[ix] == incumbent[ix].max()).sum() > 1)
    if any(mismatches.values()):
        raise ValueError(f"Different reconstructed float32 bit patterns: {mismatches}")
    changed = np.asarray(top1_changed)
    sizes = np.diff(bounds)
    report = dict(files_sha256=hashes, feeds=len(sizes), rows=len(current), native_shards=len(parts),
                  official_schema={c:str(t) for c,t in template.schema.items()}, template_order_exact=True,
                  raw_native_template_keys_exact=True, float32_bit_mismatches=mismatches,
                  changed_top1_vs_issued200=int(changed.sum()), unchanged_top1_vs_issued200=int((~changed).sum()),
                  changed_fraction=float(changed.mean()), changed_top1_by_length={
                      band:int(changed[mask].sum()) for band,mask in (("1-50", sizes <= 50), ("51-119", (sizes>50)&(sizes<120)), ("120+", sizes>=120))},
                  tied_top1_feeds=dict(submission=ties_new, issued200=ties_old),
                  tie_break="smaller item_id", public=None)
    output = HERE / "temporal-test-verified.json"
    if output.exists() and json.loads(output.read_text()) != report:
        raise ValueError("A different temporal verification receipt already exists")
    with NamedTemporaryFile("w", dir=HERE, delete=False) as tmp:
        json.dump(report, tmp, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    verify()
