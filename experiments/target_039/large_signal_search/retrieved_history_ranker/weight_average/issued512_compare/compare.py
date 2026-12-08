"""Pair archived chronological fine-tunes against the issued CPU SWA512 on identical menus."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from ... import evaluate as ev, seed_pool
from ...grouped_adaptation import checkpoint_pool, progress, run
from .. import after_fullft as ref, collect, evaluate as study, verify_mean512 as swa
from ..transport.verify_test import EXPECTED_PARENT, EXPECTED_TEMPLATE, PARENT, TEMPLATE

HERE = Path(__file__).resolve().parent
CURRENT = "cba3ea669166abdb8fd8b4c226e96dd83cfe4ebbbb791c9058bc023f31a570f8"
FIT = "033ccbb768c19904356bea05d03247bc4c3e0227b41756156d5a2fa0eef22285"
HELD = "d66c01eefa62230a0cf683bedc9488b171a774c8889f6b82257aaeeb24e4e7a4"
SCALER = "28a584374b823338571c88da611e84428edef6cc85415ed2a345e7405759d383"


def card(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, data):
    if path.exists():
        require(card(path) == data, f"Immutable report changed: {path}")
    else:
        ev.write_report(path, data)


def current():
    current_sha = ev.sha(swa.SUBMISSION)
    audited = card(swa.OUTPUT)
    progress512 = card(swa.PROGRESS)
    post = card(swa.HERE / "after-fullft-512.json")
    require(current_sha == CURRENT == audited["files_sha256"]["submission"] == progress512["release"]["sha256"]
            and audited["float32_bit_mismatches"] == {"seed_pool": 0, "submission": 0}
            and progress512["weight"] == .5 and progress512["selected"] == "mean" and progress512["eligible"]
            and post["progress_sha"] == ev.sha(swa.PROGRESS) and post["raw_sha"] == progress512["validation_sha"]
            and post["reference_test_sha"] == ref.ISSUED_FT
            and ev.sha(PARENT) == EXPECTED_PARENT == audited["files_sha256"]["public_kernel"],
            "Issued SWA512 or its recorded validation/source recipe changed")
    return audited, post


def roster(data):
    ids, users, stamps = [], [], []
    for part in sorted(Path("/tmp/avito-sequential-transducer/val").glob("[0-9][0-9][0-9]")):
        for acc, name in ((ids, "feed"), (users, "uid"), (stamps, "timestamp")):
            acc.append(np.load(part / f"{name}.npy"))
    ids, users, stamps = map(np.concatenate, (ids, users, stamps))
    sorted_idx = np.argsort(ids)
    np.testing.assert_array_equal(ids[sorted_idx], data["f"][data["off"][:-1]])
    np.testing.assert_array_equal(stamps[sorted_idx], data["t"][data["off"][:-1]])
    ext = np.zeros(len(ids), bool)
    ext[sorted_idx] = data["early"] | data["late"]
    blocked = users[ext & (users > 0)]
    fit = (stamps <= 1790110848) & ~np.isin(users, blocked)
    require((fit.sum(), ext.sum()) == (7533, 6880) and not np.any(ext & fit)
            and stamps[fit].max() < stamps[ext].min() and not np.intersect1d(users[fit], blocked).size
            and run.ids_sha(ids[fit]) == FIT and run.ids_sha(ids[ext]) == HELD, "Temporal roster changed")
    return dict(fit_feeds=7533, held_feeds=6880, fit_sha=FIT, held_sha=HELD,
                fit_timestamp_max=int(stamps[fit].max()), held_timestamp_min=int(stamps[ext].min()),
                shared_known_users=0)


def source(stage, split, keys):
    path = collect.WORK / (f"{stage}-test-lastpool.parquet" if split == "test" else f"{stage}-val.parquet")
    info = card(path.with_suffix(".json"))
    cfg = info["config"]
    models = ["last42", "last666"] if split == "test" else ["last42", "mean42", "last666", "mean666"]
    require(info["sha256"] == ev.sha(path) and cfg["models"] == models and cfg["split"] == split
            and cfg["window_end"] == stage and cfg["device"] == "cpu" and cfg["dtype"] == "bf16"
            and cfg["microbatch"] == 64, f"Source provenance changed at {split}/{stage}")
    df = pl.read_parquet(path, columns=[*ev.KEY, "last42", "last666"])
    require(df.select(ev.KEY).cast(keys.schema).equals(keys), "Unexpected endpoint coordinates")
    raw = {k: df[k].to_numpy() for k in ("last42", "last666")}
    require(all(v.dtype == np.float32 and np.isfinite(v).all() for v in raw.values()), "Invalid endpoint scores")
    return raw, info


def member(stage, split, keys, offsets, mask=None):
    raw, info = source(stage, split, keys)
    if mask is not None:
        raw = {k: v[mask] for k, v in raw.items()}
        keys = keys.filter(pl.Series(mask))
    child = run.work_for(stage) / "temporal"
    parent_card = card(collect.WORK / f"{stage}-val.json")
    require(info["config"]["sources"] == parent_card["config"]["sources"], "Test and validation graph weights differ")
    parameters = {}
    for seed in (42, 666):
        note = card(child / f"{seed}-{split}.json")
        val_note = card(child / f"{seed}-val.json")
        require((note["fit_sha"], note["held_sha"], note["held_feeds"], note["fit_random_seed"]) == (FIT, HELD, 6880, 0)
                and note["scale_sha"] == SCALER and note["optimizer_steps"] == 468 and note["device"] == "cpu"
                and note["published_trainer_blob"] == "7885cafda3f6b3eb0c959c3a05aa0fb521859c9a"
                and note["weights_sha"] == val_note["weights_sha"] and note["source"] == val_note["source"]
                and note["rows"] == len(keys) and note["fit_inputs_sha"] == ev.sha(run.HERE / "inputs-val.json"),
                f"FT recipe or validation/test weights changed at {stage}/{seed}/{split}")
        parameters[str(seed)] = dict(weights=note["weights_sha"], source=note["source"])
    mix, files = progress.tuned_scores(split, stage, keys, offsets, raw, info)
    require(np.isfinite(mix).all() and mix.dtype == np.float32, "Malformed adapted pool")
    return mix, dict(source_sha=info["sha256"], fullft=files, checkpoints=parameters)


def stages(end):
    return [k for k in (200,384,512) if k <= end]


def validate(end, smoke=False):
    audit, reference = current()
    require(ev.sha(ev.DATA) == ev.DATA_SHA, "Official validation or its masks changed")
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    ev.validate_groups(data)
    roster_proof = roster(data)
    keys, offsets = seed_pool.canonical("val")
    np.testing.assert_array_equal(offsets, data["off"])
    np.testing.assert_array_equal(keys.to_numpy(), np.column_stack((data["f"], data["i"])))
    ext = data["early"] | data["late"]
    sizes = np.diff(offsets)
    take = np.repeat(ext, sizes)
    held_off = np.r_[0, np.cumsum(sizes[ext])]
    source512 = ref.read_forecasts(collect.WORK / "512-val.parquet", keys, audit["files_sha256"]["val"])
    parent = ev.parent_validation(data, card(ev.kernel.HERE / "submission.json"))[take]
    graph512 = study.raw_model({k:v[take] for k,v in source512.items()}, "mean", "pool", held_off)
    incumbent = ref.half(parent, graph512, held_off)
    parts, inputs = {}, {}
    for stage in stages(end):
        parts[stage], inputs[str(stage)] = member(stage, "val", keys, held_off, take)
    # Identical operation ordering to the official single and equal trajectory ensemble.
    preds = dict(issued_swa512=incumbent, issued_ft200=ref.half(parent, parts[200], held_off),
                 temporal=ref.half(parent, parts[end], held_off),
                 ensemble=ref.half(parent, checkpoint_pool.average(list(parts.values()), held_off), held_off))
    judge = ev.official_scorer()
    waves = {}
    for w in ("early", "late"):
        keep = np.repeat(data[w][ext], sizes[ext])
        f,i,y = (data[k][take][keep] for k in ("f", "i", "y"))
        assessed = {k: ev.assess(v[keep], f, i, y, judge) for k,v in preds.items()}
        scores = {k: v["summary"]["ndcg"] for k,v in assessed.items()}
        np.testing.assert_allclose([scores["issued_swa512"], scores["issued_ft200"]],
                                   [reference["waves"][w]["candidate"], reference["waves"][w]["issued_ft"]],
                                   rtol=0, atol=1e-12)
        paired = {}
        for name in ("temporal", "ensemble"):
            details = ev.compare(assessed[name], assessed["issued_swa512"], y)
            paired[name] = {k: details[k] for k in
                            ("delta", "top1_helped", "top1_hurt", "top1_changed", "feeds_helped", "feeds_hurt")}
        waves[w] = dict(feeds=len(assessed["issued_swa512"]["ndcg"]), candidates=len(y), scores=scores, vs_swa512=paired)
    passed = {k: all(v["vs_swa512"][k]["delta"] > 0 for v in waves.values()) for k in ("temporal", "ensemble")}
    result = dict(stages=stages(end), outer_parent_share=.5, ft_share=.5, equal_weight_across_stages=True,
                  issued_swa512_sha=CURRENT, validation_sha=ev.DATA_SHA, swa512_raw_validation_sha=audit["files_sha256"]["val"],
                  temporal_roster=roster_proof, inputs=inputs, waves=waves, beats_swa512_both=passed)
    save(HERE / (f"smoke-{end}.json" if smoke else "adapted-512.json"), result)
    print(json.dumps({"stage": end, "waves": waves, "beats_swa512_both": passed}), flush=True)
    return result


def nomination(kind, end, result):
    label = "stage" if kind == "temporal" else "ensemble"
    path = run.HERE / f"temporal-{label}-{end}.json"
    note = card(path)
    require(note["reference_test_sha"] == ref.ISSUED_FT, "Wrong nomination comparator")
    if kind == "temporal":
        p = result["inputs"][str(end)]
        require(note["adapted"] == p["fullft"] and note["source_sha"] == p["source_sha"]
                and (note["stage"],note["graph_ft_share"],note["parent_share"]) == (end,.5,.5),
                "Nomination references different FT weights or inputs")
        expected = all(w["vs_ft200"]["delta"] > 0 and w["vs_same_stage"]["delta"] > 0 for w in note["waves"].values())
    else:
        want = {k: {x:p[x] for x in ("source_sha","fullft")} for k,p in result["inputs"].items()}
        require(note["inputs"] == want and note["stages"] == stages(end)
                and note["adapted_graph_weights"] == [1/len(want)]*len(want) and note["parent_weight"] == .5,
                "Nomination references different ensemble weights or inputs")
        expected = all(w["delta"] > 0 for w in note["waves"].values())
    for w, row in note["waves"].items():
        v = row["scores"]["candidate"] if kind == "temporal" else row["pool"]
        np.testing.assert_allclose(v, result["waves"][w]["scores"][kind], rtol=0, atol=1e-12)
    require(expected == note["eligible"], "Recorded upstream criterion disagrees with measurements")
    return bool(expected), path


def released(kind, end, val_path, receipt):
    keys, off = seed_pool.canonical("test")
    template = pl.read_parquet(TEMPLATE)
    official = template.select(ev.KEY)
    require((len(keys),len(off)-1) == (swa.ROWS,swa.FEEDS) and not official.is_duplicated().any()
            and official.sort(ev.KEY).cast(keys.schema).equals(keys) and receipt["rows"] == swa.ROWS
            and receipt["feeds"] == swa.FEEDS and ev.sha(TEMPLATE) == EXPECTED_TEMPLATE == receipt["sample_sha256"]
            and ev.sha(PARENT) == EXPECTED_PARENT == receipt["parent_sha256"] and ev.sha(val_path) == receipt["validation_sha"],
            "Test candidate set, parent or validation provenance changed")
    members, lineage = [], {}
    which = [end] if kind == "temporal" else stages(end)
    for stage in which:
        scores, info = member(stage, "test", keys, off)
        members.append(scores)
        lineage[str(stage)] = {k:info[k] for k in ("source_sha","fullft")}
    if kind == "temporal":
        require(receipt["adapted"] == lineage[str(end)]["fullft"] and receipt["source_sha"] == lineage[str(end)]["source_sha"],
                "Test nomination has a different input")
        payload = run.work_for(end) / "temporal-test-neural.parquet"
        raw = members[0]
        path = run.HERE / f"submission-graph{end}-fullft-temporal.parquet"
    else:
        require(receipt["inputs"] == lineage, "Ensemble test nomination has a different input")
        raw = checkpoint_pool.average(members, off)
        payload = run.WORK / f"temporal-ensemble-{end}.parquet"
        path = run.HERE / ("submission-graph-fullft-" + "-".join(map(str, which)) + ".parquet")
    require(Path(receipt["path"]) == path and ev.sha(path) == receipt["sha256"] and ev.sha(payload) == receipt["model_sha256"],
            "Issued parquet or intermediate archive changed")
    canonical = official.sort(ev.KEY)
    def scores(path, official_order):
        return swa.check_scores(template, official, canonical, path, ["score"], official_order)[0]
    swa.check_file_bits("adapted graph",raw,scores(payload,False))
    base = scores(PARENT, True)
    actual = scores(path, True)
    swa.check_file_bits("issued file",ref.half(base,raw,off),actual)
    return dict(file=str(path), sha256=ev.sha(path), validation_sha=ev.sha(val_path), keys=len(keys),
                feeds=len(off)-1, sample_order_exact=True, graph_and_submission_bit_mismatches=0,
                inputs=lineage, test_labels_used=False)


def deliver(end, result, wait):
    output = {}
    for k in ("temporal", "ensemble"):
        label = "stage" if k == "temporal" else "ensemble"
        nomination_path = run.HERE / f"temporal-{label}-{end}.json"
        while wait and not nomination_path.exists():
            time.sleep(5)
        eligible, val_path = nomination(k, end, result)
        row = dict(nominated=eligible, beats_swa512_both=result["beats_swa512_both"][k],
                   nomination_sha=ev.sha(val_path))
        if eligible and row["beats_swa512_both"]:
            receipt = run.HERE / (f"submission-graph{end}-fullft-temporal.json" if k == "temporal"
                                  else f"temporal-ensemble-{end}-test.json")
            while wait and not receipt.exists():
                time.sleep(5)
            row["verified_release"] = released(k,end,val_path,card(receipt))
        output[k] = row
        save(HERE / f"nomination-{end}-{k}.json", row)
        print(k, json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    end = 384 if args.smoke else 512
    while args.wait and not all((run.work_for(end) / "temporal" / f"{s}-val.json").exists() for s in (42,666)):
        time.sleep(5)
    result = validate(end, args.smoke)
    deliver(end, result, args.wait)
