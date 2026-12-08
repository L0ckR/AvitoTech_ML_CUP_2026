"""Calibrate a fixed candidate-level substitution from archived SWA512 to SWA384."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

from ... import after_fullft as ref, collect, evaluate as study, forecast, verify_mean512
from ...issued512_compare import frozen_mix
from .... import evaluate as ev, seed_pool
from ....event_counts import build as counts
from ....transfer_audit import chronological

HERE = Path(__file__).resolve().parent
GRID = (0., .5, 1.)
RULE = "1 <= sum(other_buyer_history_type_1..10) <= 10"
ALPHA = HERE / "selection.json"
VALID = HERE / "validation.json"
SUBMIT = HERE / "submission-graph-swa-causal-gate.parquet"


def doc(path):
    return json.loads(path.read_text())


def put(path, data):
    if path.exists():
        if doc(path) != data:
            raise ValueError(f"Previous frozen report differs: {path}")
        return
    with NamedTemporaryFile(mode="w", suffix=".json", dir=HERE) as tmp:
        json.dump(data, tmp, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def gate_mask(split, keys):
    path = counts.HERE / ("build-test.json" if split == "test" else "build.json")
    card = doc(path)
    proof = doc(counts.HERE / "verified.json")
    if (card["query_split"] != split or card["fields"] != list(counts.NAMES)
            or card["donor_parts"] != 512 or card["query_parts"] != 64
            or card["source_donors"] != 2455381 or card["source_events"] != 448680730
            or card["latest_donor_time"] >= card["earliest_query_time"]
            or proof["independent_replay"][split]["max_count_error"] != 0):
        raise ValueError("Wrong causal donor pool, dates or fields")
    feature_sha, order_sha = hashlib.sha256(), hashlib.sha256()
    parts = []
    for k in range(card["query_parts"]):
        ids, feed, off = (counts.arr(split,k,col) for col in ("iid","feed","offset"))
        native = np.column_stack((np.repeat(feed, np.diff(off)), ids)).astype("<i4",copy=False)
        values = np.load(counts.WORK/f"{split}-{k:03d}.npy", mmap_mode="r")
        if (values.shape != (len(ids),10) or values.dtype != np.float32 or not np.isfinite(values).all()
                or (values < 0).any() or not np.array_equal(values, np.floor(values))):
            raise ValueError("Unexpected event count matrix")
        order_sha.update(native.view("u1"))
        feature_sha.update(values.view("u1"))
        total = values.sum(axis=1,dtype=np.int64)
        parts.append(pl.DataFrame({ev.KEY[0]:native[:,0], ev.KEY[1]:native[:,1], "supported":(total >= 1) & (total <= 10)}))
    frame = pl.concat(parts).sort(ev.KEY)
    if (not frame.select(ev.KEY).cast(keys.schema).equals(keys)
            or order_sha.hexdigest() != card["query_order_sha256"] or len(keys) != card["query_rows"]
            or feature_sha.hexdigest() != card["feature_sha256"] or feature_sha.hexdigest() != proof["feature_sha256"][split]):
        raise ValueError("Count order, candidate roster or SHA changed")
    mask = frame["supported"].to_numpy()
    return mask, dict(predicate=RULE, native_keys_sha256=order_sha.hexdigest(), ten_channels_sha256=feature_sha.hexdigest(),
                      ordered_mask_sha256=digest(mask), build_sha256=ev.sha(path), replay_sha256=ev.sha(counts.HERE/"verified.json"),
                      source_donors=card["source_donors"], source_events=card["source_events"], query_feeds=card["query_feeds"],
                      selected_candidates=int(mask.sum()), total_candidates=len(mask),
                      latest_train_snapshot=card["latest_donor_time"], earliest_query_snapshot=card["earliest_query_time"])


def endpoints(split, keys, chosen, base, offsets, stage):
    path = forecast.forecast_path(split,stage)
    if not path.exists():
        raise FileNotFoundError(path)
    receipt = doc(path.with_suffix(".json"))
    settings = receipt["config"]
    if (settings["window_end"] != stage or settings["split"] != split or settings["threads"] != 3
            or settings["device"] != "cpu" or settings["dtype"] != "bf16"
            or any(len(settings["sources"][str(s)]) != 32 for s in (42,666))):
        raise ValueError("Wrong SWA forecast/weights")
    digestor = ev.sha(path)
    if split == "val":
        packet = doc(collect.HERE/f"progress-{stage}.json")
        if packet["validation_sha"] != digestor or packet["end"] != stage:
            raise ValueError("Archived official validation snapshot differs from progress")
        pool = ref.read_forecasts(path, keys, digestor)
    else:
        if receipt["sha256"] != digestor or set(settings["models"]) != {"mean42","mean666"}:
            raise ValueError("Incomplete test forecast/receipt")
        frame = pl.read_parquet(path)
        if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
            raise ValueError("Different test candidates")
        pool = {c:frame[c].to_numpy() for c in settings["models"]}
    if not all(np.isfinite(pool[c]).all() and pool[c].dtype==np.float32 for c in ("mean42","mean666")):
        raise ValueError("Nonfinite/raw dtype")
    selected = {c:pool[c][chosen] for c in ("mean42","mean666")}
    raw = study.raw_model(selected,"mean","pool",offsets)
    return ref.half(base,raw,offsets), digestor


def substitute(current, prior, mask, alpha):
    if alpha not in GRID or mask.dtype != bool or prior.shape != current.shape or mask.shape != current.shape:
        raise ValueError("Unexpected gate inputs")
    out = current.copy()
    if alpha:
        out[mask] = frozen_mix.fixed_mix(current[mask],prior[mask],alpha)
    if not np.array_equal(out[~mask].view("u4"),current[~mask].view("u4")):
        raise ValueError("A score outside the candidate gate changed")
    return out


def coverage(mask, off, labels=None):
    fed = np.add.reduceat(mask.astype("i4"), off[:-1])
    out = dict(feeds=len(fed), candidates=len(mask), passing_candidates=int(mask.sum()),
               passing_candidate_share=float(mask.mean()), feeds_with_passing_candidate=int((fed>0).sum()),
               feed_coverage=float(np.mean(fed>0)))
    if labels is not None:
        positive = labels > 0
        out.update(positives=int(positive.sum()), passing_positives=int((positive & mask).sum()),
                   positive_coverage=float(mask[positive].mean()), feeds_with_passing_positive=int(np.add.reduceat((positive & mask).astype("i4"),off[:-1]).astype(bool).sum()))
    return out


def select():
    keys, y, off, parents = chronological.calibration_data()
    all_keys, axis = seed_pool.canonical("val")
    mask, origin = gate_mask("val", all_keys)
    with np.load(ev.DATA) as data:
        rows = np.repeat(data["cal"],np.diff(axis))
    if not all_keys.filter(pl.Series(rows)).cast(keys.schema).equals(keys):
        raise ValueError("Expected canonical chronological roster")
    calibrated = doc(frozen_mix.SELECTION)
    swa, sha512 = endpoints("val", all_keys, rows, parents["chronological_refit"], off, 512)
    other, sha384 = endpoints("val", all_keys, rows, parents["chronological_refit"], off, 384)
    if digest(swa) != calibrated["scores_sha256"]["swa512"]:
        raise ValueError("Different nested issued-scale SWA512 reference")
    mask = mask[rows]
    judge = ev.official_scorer()
    f, i = (keys[k].to_numpy() for k in ev.KEY)
    curve = [ev.assess(substitute(swa,other,mask,a),f,i,y,judge)["summary"]["ndcg"] for a in GRID]
    np.testing.assert_allclose(curve[0], calibrated["full_ndcg"][0], rtol=0, atol=1e-12)
    result = dict(grid=list(GRID), rule=RULE, alpha=GRID[int(np.argmax(curve))], full_ndcg=curve,
                  tie="smallest alpha", required="positive full NDCG delta versus exact issued SWA512 on both external waves",
                  replacement="Within the candidate mask, (1-alpha)*issued-scale SWA512+alpha*issued-scale SWA384 with float64 arithmetic and one final float32 cast. Each endpoint uses one half parent and one half standardized equal-z pool of two train-only means.",
                  schedule={n:calibrated["chronology"][n] for n in ("inner_fit","calibration","early","late")},
                  nested_parent="3,769 strictly earlier feeds; calibration and external buyer purge; only calibration targets used for selection",
                  calibration_coverage=coverage(mask,off,y), donor_proof=origin,
                  provenance=dict(val=ev.DATA_SHA, previous_inner_sha256=ev.sha(frozen_mix.SELECTION), raw512=sha512, raw384=sha384,
                                  surrogate=ev.sha(chronological.SCORES), inner_swa512=digest(swa), inner_swa384=digest(other)))
    put(ALPHA,result)
    print("frozen alpha",result["alpha"],curve,ev.sha(ALPHA),flush=True)
    return result


def validate():
    receipt = doc(ALPHA)
    a = receipt["alpha"]
    if receipt["rule"] != RULE or GRID[int(np.argmax(receipt["full_ndcg"]))] != a or receipt["grid"] != list(GRID):
        raise ValueError("Frozen selection differs from the evaluated protocol")
    keys, axis = seed_pool.canonical("val")
    gate, proof = gate_mask("val",keys)
    if proof != receipt["donor_proof"]:
        raise ValueError("Validation feature lineage changed after calibration")
    with np.load(ev.DATA) as ar:
        data = dict(ar)
    ref_receipt = doc(ev.kernel.HERE/"submission.json")
    base = ev.parent_validation(data,ref_receipt)
    card = doc(collect.HERE/"progress-512.json")
    attestation = doc(verify_mean512.OUTPUT)["files_sha256"]
    if (attestation["public_kernel"] != ev.PARENT_SHA or ev.sha(verify_mean512.SUBMISSION) != attestation["submission"]
            or attestation["submission"] != card["release"]["sha256"] or card["selected"] != "mean" or card["weight"] != .5):
        raise ValueError("Unexpected issued SWA512")
    judge = ev.official_scorer()
    results = {}
    for name in ("early","late"):
        group = data[name]
        rows = np.repeat(group,np.diff(axis))
        off = np.r_[0,np.diff(axis)[group].cumsum()]
        swa, sha = endpoints("val",keys,rows,base[rows],off,512)
        old, earlier_sha = endpoints("val",keys,rows,base[rows],off,384)
        if (sha != receipt["provenance"]["raw512"] or sha != attestation["val"]
                or earlier_sha != receipt["provenance"]["raw384"]):
            raise ValueError("Models changed between the two stages")
        mask = gate[rows]
        predicted = substitute(swa,old,mask,a)
        f,i,y = (data[c][rows] for c in ("f","i","y"))
        original, candidate = (ev.assess(v,f,i,y,judge) for v in (swa,predicted))
        np.testing.assert_allclose(original["summary"]["ndcg"],card["waves"][name]["ndcg"]["mean"],rtol=0,atol=1e-12)
        paired = ev.compare(candidate,original,y)
        results[name] = dict(coverage=coverage(mask,off,y), original=original["summary"]["ndcg"], gate=candidate["summary"]["ndcg"],
                             delta=paired["delta"], top1_helped=paired["top1_helped"], top1_hurt=paired["top1_hurt"],
                             top1_changed=paired["top1_changed"], feeds_helped=paired["feeds_helped"], feeds_hurt=paired["feeds_hurt"],
                             score_bits_different_inside=int(np.count_nonzero(swa[mask].view("u4")!=predicted[mask].view("u4"))),
                             score_bits_different_outside=0, unchanged_outside=int((~mask).sum()),
                             baseline_score_sha256=digest(swa), output_score_sha256=digest(predicted))
    eligible = a > 0 and all(w["delta"] > 0 for w in results.values())
    result = dict(alpha=a,rule=RULE,selection_sha256=ev.sha(ALPHA), issued_swa512_sha256=attestation["submission"],
                  reference_kernel_sha256=ev.PARENT_SHA, waves=results, passes_both=eligible,
                  decision="build local test only from matching archived test predictions" if eligible else "retain issued SWA512")
    put(VALID,result)
    print("external",[(k,v["delta"],v["top1_helped"],v["top1_hurt"]) for k,v in results.items()],"eligible",eligible,flush=True)
    return result


def release():
    validation = validate()
    if not validation["passes_both"]:
        return
    if not forecast.forecast_path("test",384).exists():
        print("Eligible. Awaiting archived 384-test.parquet and its CPU two-seed SWA provenance.",flush=True)
        return
    keys, off = seed_pool.canonical("test")
    mask, proof = gate_mask("test",keys)
    audit = doc(verify_mean512.OUTPUT)["files_sha256"]
    if ev.sha(verify_mean512.PARENT) != ev.PARENT_SHA or ev.sha(ev.TEMPLATE) != audit["template"]:
        raise ValueError("Test parent or template differs from the issued model")
    base, issued = (ev.keyed_scores(p,keys) for p in (verify_mean512.PARENT, verify_mean512.SUBMISSION))
    for end in (512,384):
        conf = [doc(forecast.forecast_path(s,end).with_suffix(".json"))["config"] for s in ("val","test")]
        if conf[0]["sources"] != conf[1]["sources"]:
            raise ValueError("Source weights disagree across val and test")
    current, sha = endpoints("test",keys,slice(None),base,off,512)
    other, sha384 = endpoints("test",keys,slice(None),base,off,384)
    np.testing.assert_array_equal(current.view("u4"),issued.view("u4"))
    if sha != audit["test"]:
        raise ValueError("SWA512 test forecast differs")
    score = substitute(issued,other,mask,validation["alpha"])
    seed_pool.publish(keys.with_columns(pl.Series("score",score)),SUBMIT,"test",keys)
    actual = pl.read_parquet(SUBMIT)
    template = pl.read_parquet(ev.TEMPLATE)
    if actual.schema != template.schema or not actual.select(ev.KEY).equals(template.select(ev.KEY)):
        raise ValueError("Written test schema or key order mismatch")
    reread = actual.sort(ev.KEY)["score"].to_numpy()
    np.testing.assert_array_equal(reread.view("u4"),score.view("u4"))
    np.testing.assert_array_equal(reread[~mask].view("u4"),issued[~mask].view("u4"))
    put(HERE/"test.json",dict(path=str(SUBMIT), sha256=ev.sha(SUBMIT),validation_sha256=ev.sha(VALID),
                             alpha=validation["alpha"], template_sha256=audit["template"], raw384_sha256=sha384,
                             raw512_sha256=sha, issued_swa512_sha256=audit["submission"],coverage=coverage(mask,off),
                             feature_proof=proof, official_score_bits_exact=True, score_bits_different_outside=0))
    print(SUBMIT,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","validate","release"))
    args = p.parse_args()
    {"calibrate":select,"validate":validate,"release":release}[args.stage]()
