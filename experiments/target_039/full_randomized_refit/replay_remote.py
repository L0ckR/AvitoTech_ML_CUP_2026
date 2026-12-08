"""Check an actual three-seed refit and independently reconstruct its test ranking."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import KEYS, SEEDS, checked_scores, digest, independent_ensemble, ordinal

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text())


def validate_runs(remote, bundle, original, raw_val, keys, build, build_sha256):
    # Use the exact originally packaged scheduler and label hashing.
    sys.path.insert(0,str(bundle))
    from fit_refit import BATCH, BUDGET, RATE, STEPS, label_hash, tensor_hash
    from refit_full import FULL, input_labels, make_plan

    meta, labels = input_labels(raw_val/"impressions")
    if label_hash(labels) != build["fit_label_sha256"]:
        raise ValueError("Complete randomized labels differ from the pinned build")
    source, receipts = [], {}
    for seed in SEEDS:
        folder = remote/f"runs/seed-{seed}"
        receipt = read_json(folder/"run.json")
        expected = {
            "state":"completed","seed":seed,"held_out_randomized_feeds":0,
            "build_sha256":build_sha256,"anchor_sha256":build["anchors"][str(seed)],
            "fit_label_sha256":build["fit_label_sha256"],"pass_sizes":[FULL,BUDGET-FULL],
            "actual_steps":STEPS,"observed_feeds":BUDGET,"unique_fit_feeds":FULL,"actual_lr":RATE,
            "dtype":"float32",
        }
        if any(receipt.get(k)!=v for k,v in expected.items()):
            mismatch={k:[receipt.get(k),v] for k,v in expected.items() if receipt.get(k)!=v}
            raise ValueError(f"Unexpected training contract for seed {seed}: {mismatch}")
        if digest(original/f"seed-{seed}/pretrained.pt") != expected["anchor_sha256"]:
            raise ValueError(f"Local reference checkpoint differs for seed {seed}")
        artifacts = {"model_sha256":"model.pt","prediction_sha256":"submission.parquet",
                     "fit_occurrences_sha256":"fit-occurrences.parquet"}
        if any(digest(folder/file)!=receipt[key] for key,file in artifacts.items()):
            raise ValueError(f"Downloaded data differ from the seed-{seed} receipt")
        order = meta[make_plan(meta,seed)].select("feed_id","timestamp")
        visits = pl.read_parquet(folder/"fit-occurrences.parquet")
        if not visits.select(order.columns).equals(order):
            raise ValueError(f"Feed order differs for seed {seed}")
        np.testing.assert_array_equal(visits["step"].to_numpy(),np.repeat(np.arange(1,STEPS+1),BATCH))
        if tensor_hash(order["feed_id"].to_numpy())!=receipt["ordered_feed_sha256"]:
            raise ValueError(f"Reported input hash differs for seed {seed}")
        source.append(checked_scores(folder/"submission.parquet",keys))
        receipts[seed] = receipt
    return source, receipts


def geometry(keys, candidate, incumbent, test_root):
    feed,item = (keys[k].to_numpy() for k in KEYS)
    ids, starts, counts = np.unique(feed,return_index=True,return_counts=True)
    gate = (counts>=51)&(counts<=119)
    rows_in_gate = np.repeat(gate,counts)
    final_rank = ordinal(feed,item,candidate)
    incumbent_rank = ordinal(feed,item,incumbent)
    changed = np.logical_or.reduceat(final_rank!=incumbent_rank,starts)
    top = np.repeat(counts,counts)
    changed_top = np.logical_or.reduceat((final_rank!=incumbent_rank)&((top==final_rank)|(top==incumbent_rank)),starts)
    if changed[gate].any():
        raise ValueError("SID-gated rankings are supposed to be exact")
    raw = pl.scan_parquet(sorted((test_root/"impressions").glob("*.parquet")))
    meta = raw.select("feed_id","timestamp").sort("feed_id").collect()
    np.testing.assert_array_equal(ids,meta["feed_id"].to_numpy())
    key_replay = (
        raw.select(*KEYS).explode("item_id").with_columns(pl.col(KEYS).cast(pl.Int64)).sort(*KEYS).collect()
    )
    if not key_replay.equals(keys):
        raise ValueError("Official test impressions differ from the exported keys")
    times = meta["timestamp"].to_numpy()
    unique,n = np.unique(times,return_counts=True)
    boundary = unique[np.argmin(np.abs(n.cumsum() - .30*len(ids)))]
    public_proxy = times<=boundary
    cases = {"whole_test":np.ones(len(ids),dtype=bool),"approx_public":public_proxy,
             "approx_private":~public_proxy}
    return {
        "feeds":int(len(ids)),"candidate_rows":len(keys),"sid_gated_feeds":int(gate.sum()),
        "sid_gated_rows":int(rows_in_gate.sum()),"approx_public_boundary":int(boundary),
        "changes":{k:{"feeds":int(v.sum()),"changed_feeds":int((changed&v).sum()),
                      "changed_first_item":int((changed_top&v).sum()),
                      "feeds_preserved_at_sid_gate":int((v&gate).sum())} for k,v in cases.items()},
    }


def run(args):
    package = args.bundle/"kaggle/run.py"
    expected_package = read_json(HERE/"kaggle-verification.json")
    if digest(package)!=expected_package["script_sha256"]:
        raise ValueError("Kaggle source differs from the pinned package")
    assignment = ast.parse(package.read_text()).body[0]
    build_text = ast.literal_eval(assignment.value)["build.json"]
    build = json.loads(build_text)
    build_sha256 = hashlib.sha256(build_text.encode()).hexdigest()
    worker = read_json(args.remote/"full-randomized-refit.json")
    if worker["state"]!="completed" or worker["build_sha256"]!=build_sha256:
        raise ValueError("Need the completed pinned Kaggle refit")
    manifest = read_json(args.remote/"export/manifest.json")
    if (worker["export"]!=manifest or not manifest["candidate"] or manifest["state"]!="exported"
            or manifest["public_ndcg"] is not None or manifest["heldout_ndcg"] is not None):
        raise ValueError("Unexpected remote export state")
    candidate_path = args.remote/"export"/manifest["file"]
    if candidate_path.parent!=args.remote/"export" or digest(candidate_path)!=manifest["sha256"]:
        raise ValueError("Candidate file differs from the committed export")
    if digest(args.template)!=build["template_sha256"]:
        raise ValueError("Wrong official test template")
    keys = pl.read_parquet(args.template,columns=KEYS).cast({k:pl.Int64 for k in KEYS}).sort(*KEYS)
    if keys.height!=2_904_806 or keys.select(pl.struct(KEYS).n_unique()).item()!=keys.height:
        raise ValueError("Test keys must be complete and unique")
    source, receipts = validate_runs(args.remote,args.bundle,args.original,args.raw_val,keys,build,build_sha256)
    if manifest["source_sha256"]!={str(seed):row["prediction_sha256"] for seed,row in receipts.items()}:
        raise ValueError("Candidate was assembled from a different set of forecasts")
    if pl.read_parquet_schema(candidate_path)!={"feed_id":pl.Int32,"item_id":pl.Int32,"score":pl.Float32}:
        raise ValueError("Incorrect submission schema")
    final = checked_scores(candidate_path,keys)["score"].to_numpy()
    if digest(args.sid)!=expected_package["published_sid_file_sha256"]:
        raise ValueError("Wrong incumbent Public artifact")
    original = checked_scores(args.sid,keys)["score"].to_numpy()
    widths = keys.group_by("feed_id").len().sort("feed_id")["len"].to_numpy()
    selected = np.repeat((widths>=51)&(widths<=119),widths)
    np.testing.assert_array_equal(final[selected].view(np.uint32),original[selected].view(np.uint32))
    np.testing.assert_array_equal(final[~selected], independent_ensemble(source)[~selected])
    feed,item = (keys[k].to_numpy() for k in KEYS)
    if (not np.isfinite(final).all() or
            pl.DataFrame({"feed_id":feed,"score":final}).select(pl.struct("feed_id","score").n_unique()).item()!=len(keys)):
        raise ValueError("Expected finite scores and strict ranks per feed")
    overview = geometry(keys,final,original,args.test)
    if (overview["feeds"],overview["sid_gated_feeds"],overview["sid_gated_rows"])!=(28595,7704,624449):
        raise ValueError("Unexpected counts in exported SID policy")
    return {
        "state":"verified_exploratory_candidate","candidate":str(candidate_path),"candidate_sha256":manifest["sha256"],
        "test":overview,"train":{str(k):{"applied_updates":v["actual_steps"],"unique_feeds":v["unique_fit_feeds"],
                                        "visits":v["observed_feeds"],"ordered_feed_sha256":v["ordered_feed_sha256"]}
                                for k,v in receipts.items()},
        "label_sha256":build["fit_label_sha256"],"independently_reconstructed_all_ranks":True,
        "sid_score_bits_exact":True,"public_ndcg":None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("remote","bundle","original","raw-val","test","template","sid","output"):
        parser.add_argument(f"--{arg}",type=Path,required=True)
    args = parser.parse_args()
    result = run(args)
    partial = args.output.with_suffix(".json.partial")
    partial.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    partial.replace(args.output)
