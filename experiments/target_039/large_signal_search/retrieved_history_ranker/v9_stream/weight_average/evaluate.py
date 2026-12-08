"""Calibrate a two-seed graph/v9 blend and assess dense weight averaging versus the matched last state."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl
import torch

from .. import full_epochs, learn
from . import collect as dense
from ..complement16 import against_swa, check
from ... import evaluate as ev, seed_pool
from ...transfer_audit import chronological
from ...weight_average import collect as graph
from ...weight_average.issued512_compare import frozen_mix

HERE=Path(__file__).resolve().parent
PROTOCOL=HERE/"protocol.md"
ENDS=(1024,2560,5120)
GRID=(0.,1/8,1/4,1/2)
SOURCE=learn.ROOT/"v9-adam23-gpu"
AVERAGE=learn.ROOT/"v9-adam23-mean32"
CPU_LAST=learn.ROOT/"v9-adam23-mean32-last-cpu"
WORK=learn.ROOT/"v9-adam23-mean32-monitor"


def read(path):
    return json.loads(path.read_text())


def save(path, note):
    """Atomic, immutable scientific receipt."""
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        if read(path)!=note:
            raise ValueError(f"Different existing result at {path}")
        return
    with NamedTemporaryFile(dir=path.parent,mode="w") as tmp:
        json.dump(note,tmp,indent=2,allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name,path)


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).view("u1")).hexdigest()


def weights(end):
    path=AVERAGE/f"{end}-lineage.json"
    link=read(path)
    if (end not in ENDS or link["end"]!=end or link["start"]!=end-31 or link["recipe_sha"]!=full_epochs.RECIPE_SHA):
        raise ValueError("Window endpoints or v9 recipe changed")
    recs=link["records"]
    if ([r["index"] for r in recs] != list(range(end-31,end+1)) or link["protocol"]!=dense.PROTOCOL
            or link["mean_checkpoint_sha"] != ev.sha(AVERAGE/f"{end}.pt")
            or link["last_checkpoint_sha"] != ev.sha(SOURCE/f"{end}.pt")):
        raise ValueError("Window source list or archived model SHA differs")
    last=torch.load(SOURCE/f"{end}.pt",map_location="cpu",weights_only=True)
    if last["index"]!=end or last["step"]!=recs[-1]["step"] or full_epochs.stamp_json(last["recipe"])!=link["recipe_sha"]:
        raise ValueError("Window and native final checkpoint refer to different training states")
    records=last["records"][-32:]
    if len(records)!=32: raise ValueError("Missing native progress records")
    for i,(row,source) in enumerate(zip(recs,records,strict=True)):
        if row["index"]!=source["index"] or row["step"]!=source["step"] or dense.signature(source)!=row["record_sha"]:
            raise ValueError("Unexpected original training index")
        for k in ("part","updates","eligible_sha","native_keys_sha","donor_sha"):
            if row[k]!=source[k]:
                raise ValueError(f"Native v9 record field {k} does not match captured window")
        if i and row["step"]!=recs[i-1]["step"]+row["updates"]:
            raise ValueError("Window updates do not agree with the native optimizer counter")
        if row["source_kind"]=="resume":
            if row["resume_sha"]!=row["source_file_sha"]:
                raise ValueError("Source SHA differs from the recorded native resume")
        elif not (row["source_kind"]=="repaired_native_milestone" and row["resume_sha"] is None
                  and row["index"]==end and row["source_file_sha"]==link["last_checkpoint_sha"]):
            raise ValueError("Wrong reconstructed endpoint")
        for k in ("source_file_sha","model_sha"):
            if len(row[k])!=64 or any(c not in "0123456789abcdef" for c in row[k]):
                raise ValueError("Invalid retained source SHA")
    if dense.tensors_sha(last["model"])!=recs[-1]["model_sha"]:
        raise ValueError("The final model tensors differ from the original training run")
    return dict(lineage_sha=ev.sha(path),mean_sha=link["mean_checkpoint_sha"],last_sha=link["last_checkpoint_sha"],
                source_recipe_sha=link["recipe_sha"],first_index=link["start"],last_index=end,optimizer_updates=last["step"])


def raw(folder,end,split,keys,expected,matched_cpu=False):
    src=folder/f"{end}-{split}.parquet"
    note=read(src.with_suffix(".json"))
    if (ev.sha(folder/f"{end}.pt")!=expected or note["ckpt_sha"]!=expected or note["pred_sha"]!=ev.sha(src)
            or note["rows"]!=len(keys) or note["split"]!=split):
        raise ValueError("A native checkpoint or forecast differs from its receipt")
    if matched_cpu:
        cfg=read(folder/f"{end}-{split}-cpu-settings.json")
        if cfg!=cpu_contract(end,split,expected):
            raise ValueError("The CPU projection has different settings")
    scores=ev.keyed_scores(src,keys)
    return scores, dict(checkpoint_sha=expected, forecast_sha=note["pred_sha"], rows=len(keys))


def cpu_contract(end,split,checksum):
    return dict(index=end,split=split,checkpoint_sha=checksum,device="cpu",dtype="bfloat16",threads=2,
                micro_feeds=32,micro_slots=3072,native_predict_sha=ev.sha(learn.HERE/"predict.py"))


def receipts(end):
    return HERE/f"selection-{end}.json",HERE/f"validation-{end}.json"


def mix(base,raw_score,offsets,share):
    if share not in GRID or raw_score.shape!=base.shape:
        raise ValueError("Invalid overlay")
    return ev.mixture(base,raw_score,ev.standardized(base,offsets),ev.standardized(raw_score,offsets),share)


def choose(end, *, smoke=False):
    keys,y,off,parents=chronological.calibration_data()
    complete,axis=seed_pool.canonical("val")
    with np.load(ev.DATA) as ar:
        rows=np.repeat(ar["cal"],np.diff(axis))
    if not complete.filter(pl.Series(rows)).cast(keys.schema).equals(keys):
        raise ValueError("Nested calibration keys differ")
    base,base_sha=frozen_mix.finalized_swa(complete,axis,rows,parents["chronological_refit"],off)
    nested=read(frozen_mix.SELECTION)
    if array_sha(base)!=nested["scores_sha256"]["swa512"]:
        raise ValueError("Nested historical baseline scores changed")
    if smoke:
        assert end==512
        proposal,meta=against_swa.source(end,"val",complete)
        trained=dict(kind="control-only smoke on a single existing last/GPU state",source_checkpoint_sha=meta["ckpt_sha"])
    else:
        trained=weights(end)
        proposal,meta=raw(AVERAGE,end,"val",complete,trained["mean_sha"],True)
    f,i=(keys[k].to_numpy() for k in ev.KEY)
    judge=ev.official_scorer()
    proposal=proposal[rows]
    # The official scorer checks each scalar. Reduce in sorted feed order so an
    # identical restart has identical bits even when Polars aggregates in parallel.
    curve=[float(ev.assess(mix(base,proposal,off,w),f,i,y,judge)["ndcg"].mean()) for w in GRID]
    np.testing.assert_allclose(curve[0],nested["full_ndcg"][0],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(mix(base,proposal,off,0.).view("u4"),base.view("u4"))
    chosen=GRID[int(np.argmax(curve))]
    result=dict(end=end,smoke=smoke,protocol_sha=ev.sha(PROTOCOL),training=trained,validation_source=meta,
                nested_graph_validation_sha=base_sha,nested_scores_sha=array_sha(base),temporal_proxy_sha=ev.sha(chronological.SCORES),
                nested_ensemble_receipt_sha=ev.sha(frozen_mix.SELECTION),calibration_feeds=len(off)-1,rows=len(y),
                chronological_proxy_training_feeds=3769,chronology=nested["chronology"],grid=list(GRID),full_ndcg=curve,
                weight=chosen,tie_break="minimum v9 weight",official_validation_sha=ev.DATA_SHA)
    if not smoke:
        save(receipts(end)[0],result)
    return result


def validate(end, *, smoke=False, diagnostic_selection=None):
    selection_path, verdict_path = receipts(end)
    frozen = diagnostic_selection if smoke else read(selection_path)
    if (frozen["end"] != end or frozen["smoke"] != smoke or frozen["protocol_sha"] != ev.sha(PROTOCOL)
            or frozen["grid"] != list(GRID) or frozen["weight"] != GRID[np.argmax(frozen["full_ndcg"])]):
        raise ValueError("Different frozen calibration decision")
    keys, offsets = seed_pool.canonical("val")
    native_gpu, gpu_info = against_swa.source(end, "val", keys)
    if smoke:
        if end != 512 or gpu_info != frozen["validation_source"]:
            raise ValueError("Smoke requires the genuine last-512 historical forecast")
        mean = last = native_gpu
        inputs = {"existing_single_gpu_forecast":gpu_info}
    else:
        trained = weights(end)
        if trained != frozen["training"]:
            raise ValueError("Source lineage changed after the calibration freeze")
        mean, mean_info = raw(AVERAGE,end,"val",keys,trained["mean_sha"],True)
        last, last_info = raw(CPU_LAST,end,"val",keys,trained["last_sha"],True)
        if mean_info != frozen["validation_source"] or last_info["checkpoint_sha"] != gpu_info["ckpt_sha"]:
            raise ValueError("Control and validation forecasts differ from the registered checkpoints")
        inputs = {"mean_cpu":mean_info, "last_cpu":last_info, "last_gpu":gpu_info}
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    card,_ = against_swa.issued()
    parent = ev.parent_validation(data,read(ev.kernel.HERE/"submission.json"))
    base, graph_sha = frozen_mix.finalized_swa(keys,offsets,np.ones(len(keys),bool),parent,offsets)
    if graph_sha != card["validation_sha"] or graph_sha != frozen["nested_graph_validation_sha"]:
        raise ValueError("Different issued reference")
    weight = frozen["weight"]
    combined = {k:mix(base,v,offsets,weight) for k,v in (("mean",mean),("last",last),("last_gpu",native_gpu))}
    scorer = ev.official_scorer()
    waves, standalone = {}, {}
    gpu_judgement = SOURCE/f"{end}-comparison.json"
    gpu_reference = read(gpu_judgement)["waves"] if gpu_judgement.is_file() else None
    native = {"mean":mean, "last":last, "last_gpu":native_gpu}
    for name in ("all","early","late"):
        mask = np.ones(len(keys),bool) if name=="all" else np.repeat(data[name],np.diff(offsets))
        f,i,y = (data[k][mask] for k in ("f","i","y"))
        standalone[name] = {}
        for k, values in native.items():
            # The smoke uses one single forecast; compute its NDCG once per wave.
            if smoke and k != "mean":
                metric = standalone[name]["mean"]
            else:
                metric = float(ev.assess(values[mask],f,i,y,scorer)["ndcg"].mean())
            standalone[name][k] = metric
        if gpu_reference:
            np.testing.assert_allclose(standalone[name]["last_gpu"],gpu_reference[name]["native_v9"],rtol=0,atol=1e-12)
        if name == "all":
            continue
        measured = {k:ev.assess(values[mask],f,i,y,scorer) for k,values in {"swa512":base,**combined}.items()}
        ndcg = {k:float(v["ndcg"].mean()) for k,v in measured.items()}
        np.testing.assert_allclose(ndcg["swa512"],card["waves"][name]["ndcg"]["mean"],rtol=0,atol=1e-12)
        differences = {k:check.summary(measured["mean"],measured[k],y) for k in ("swa512","last","last_gpu")}
        waves[name] = dict(feeds=len(measured["mean"]["ndcg"]), candidates=len(y), full_ndcg=ndcg,
                           mean_versus=differences, matched_cpu_last_vs_gpu_last=check.summary(measured["last"],measured["last_gpu"],y))
        if smoke:
            anchor = read(check.HERE/"swa-512.json")["waves"][name]
            old = ev.assess(against_swa.mix(base,native_gpu,offsets)[mask],f,i,y,scorer)
            np.testing.assert_allclose(old["summary"]["ndcg"],anchor["ndcg"]["plus_v9"],rtol=0,atol=1e-12)
            assert differences["last"]["delta"] == 0
            waves[name]["independent_archive_one_eighth"] = float(old["ndcg"].mean())
    eligible = not smoke and weight > 0 and all(
        wave["mean_versus"][k]["delta"] > 0 for wave in waves.values() for k in ("swa512","last"))
    result = dict(end=end,smoke=smoke,eligible=eligible,weight=weight,protocol_sha=ev.sha(PROTOCOL),
                  selection_sha=None if smoke else ev.sha(selection_path),inputs=inputs,official_sha=ev.DATA_SHA,
                  issued_swa512_sha=against_swa.ISSUED,graph_validation_sha=graph_sha,
                  raw_standalone_full_ndcg=standalone,waves=waves)
    if smoke:
        result["scope"] = "Same single historical forecast in all three slots; no weight-averaged model evaluated."
        result["control_only_calibration"] = frozen
        save(WORK/"smoke512-verified.json",result)
    else:
        save(verdict_path,result)
    return result


def release(end):
    selection, verdict_path = receipts(end)
    verdict = read(verdict_path)
    if (verdict["end"]!=end or verdict["selection_sha"]!=ev.sha(selection)
            or verdict["protocol_sha"]!=ev.sha(PROTOCOL) or verdict["smoke"]):
        raise ValueError("Invalid external verdict")
    passed = verdict["weight"] > 0 and all(verdict["waves"][w]["mean_versus"][k]["delta"]>0
                                          for w in ("early","late") for k in ("last","swa512"))
    if passed != verdict["eligible"]:
        raise ValueError("Release status is inconsistent with the external comparisons")
    if not passed:
        return None
    trained = weights(end)
    frozen = read(selection)
    if verdict["weight"]!=frozen["weight"] or trained!=frozen["training"]:
        raise ValueError("Frozen weight or lineage differs")
    keys,offsets = seed_pool.canonical("test")
    _, baseline_path = against_swa.issued()
    if ev.sha(ev.TEMPLATE)!=read(graph.HERE/"mean512-test-verified.json")["files_sha256"]["template"]:
        raise ValueError("Official test template changed")
    parent = ev.keyed_scores(baseline_path,keys)
    new,info = raw(AVERAGE,end,"test",keys,trained["mean_sha"],True)
    values = mix(parent,new,offsets,verdict["weight"])
    path = HERE/f"submission-swa512-v9-mean32-{end}.parquet"
    seed_pool.publish(keys.with_columns(pl.Series("score",values)),path,"test",keys)
    np.testing.assert_array_equal(ev.keyed_scores(path,keys).view("u4"),values.view("u4"))
    result = dict(end=end,weight=verdict["weight"],rows=len(keys),feeds=len(offsets)-1,
                  template_sha=ev.sha(ev.TEMPLATE),validation_sha=ev.sha(verdict_path),selection_sha=ev.sha(selection),
                  inputs=info,lineage_sha=trained["lineage_sha"],swa512_sha=against_swa.ISSUED,
                  all_score_bits_verified=True,path=str(path),sha256=ev.sha(path))
    save(HERE/f"test-{end}.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("smoke","calibrate","validate","release"))
    p.add_argument("--end",type=int,choices=ENDS)
    a=p.parse_args()
    if a.stage=="smoke":
        out=validate(512,smoke=True,diagnostic_selection=choose(512,smoke=True))
    elif a.end is None:
        p.error("--end is required outside smoke")
    else:
        out={"calibrate":choose,"validate":validate,"release":release}[a.stage](a.end)
    print(json.dumps(out,ensure_ascii=False),flush=True)
