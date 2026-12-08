"""Build the actual pre-window train block with the upstream PyTorch loader and compare its cloud copy."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data import loader
from avito_ranker.data.flatten import read_feeds
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.features.store import load_input
from avito_ranker.features.trajectory_encoder.corpus import window_bounds
from avito_ranker.model.inputs import InputView

from .kaggle_inputs import write_json
from .kaggle_package import WORK
from .ranker_pack import columns, key
from .storage import digest


def native():
    table=read_feeds("train")
    times=table["timestamp"].to_numpy()
    active=np.zeros(len(table),bool)
    for window in (1,2,3):
        begin,end=window_bounds(window)
        active|=(times>=begin)&(times<end)
    early=np.flatnonzero(~active)
    if not np.array_equal(early,np.arange(len(early))):
        raise ValueError("The original dates do not give a contiguous early block")
    size=int(table["M"].to_numpy()[early].sum(dtype=np.int64))
    cols=columns()
    arrays={c.file:load_input("train",c.file) for c in cols if c.file not in ENCODER_INPUTS}
    view=InputView(tuple(cols))
    output=WORK/"native-ranker-early"
    output.mkdir(parents=True,exist_ok=True)
    matrix=output/"early.npy"
    pending=matrix.with_suffix(".pending")
    tensor=np.lib.format.open_memmap(pending,mode="w+",dtype=np.float16,shape=(size,len(cols)))
    sha=hashlib.sha256()
    torch.set_num_threads(4)
    for lo in range(0,size,262144):
        stop=min(size,lo+262144)
        def load(_split,name,**_kwargs):
            if name in ENCODER_INPUTS:
                # Native train_columns leaves every earlier row NaN in all six raw files.
                return np.full(stop-lo,np.nan,np.float32)
            return arrays[name][lo:stop]
        with patch.object(loader,"load_input",load):
            block=loader._inputs_on_device("train",view,torch.device("cpu")).numpy()
        sha.update(memoryview(block).cast("B"))
        tensor[lo:stop]=block
    tensor.flush()
    del tensor
    pending.replace(matrix)
    result=dict(rows=size,feeds=len(early),columns=[list(key(c)) for c in cols],bytes=matrix.stat().st_size,
                payload_sha256=sha.hexdigest(),sha256=digest(matrix))
    write_json(output/"native.json",result)
    print(result["rows"],result["bytes"],result["sha256"],flush=True)


def compare():
    local=WORK/"native-ranker-early"
    reference=json.loads((local/"native.json").read_text())
    folder=WORK/"verified-preparation/ranker_block_early/ranker-block"
    marker=folder/"fdx-ranker-block-early.json"
    record=json.loads(marker.read_text())
    for k in ("columns","bytes","sha256","payload_sha256"):
        if record[k]!=reference[k]:
            raise ValueError(f"The complete original and cloud early matrices differ in {k}")
    if (record["first_feed"]!=0 or record["first_row"]!=0 or record["end_feed"]!=reference["feeds"]
            or record["end_row"]!=reference["rows"]):
        raise ValueError("Different official early rows")
    proof=folder/"early-probe.npz"
    if digest(proof)!=record["probe_sha256"]:
        raise ValueError("Incorrect downloaded probe")
    matrix=np.load(local/"early.npy",mmap_mode="r")
    with np.load(proof) as data:
        rows=data["rows"]
        np.testing.assert_array_equal(matrix[rows].view(np.uint16),data["values"].view(np.uint16))
    write_json(Path(__file__).with_name("kaggle-ranker-early-replay.json"),dict(
        kaggle="locker222/avito-fdx-ranker-block-early-20261123/1",receipt_sha256=digest(marker),
        feeds=reference["feeds"],rows=reference["rows"],complete_native_columns=len(reference["columns"]),
        matrix_bytes=reference["bytes"],matrix_sha256=reference["sha256"],downloaded_probe_rows=len(rows)))
    print(f"Verified {len(rows)} downloaded probes and the complete native {matrix.shape} matrix",flush=True)


def complete_probes():
    ledger=json.loads((WORK/"ranker-campaign.json").read_text())["blocks"]
    cols=columns()
    native=InputView(tuple(cols))
    checked={}
    for part in ("early","window1","window2","window3","val","test"):
        if part=="early":
            compare()
            checked[part]=json.loads(Path(__file__).with_name("kaggle-ranker-early-replay.json").read_text())["downloaded_probe_rows"]
            continue
        job=ledger[part]
        folder=WORK/job["ref"].split("/")[1]/"ranker-block"
        spec=json.loads((folder/("fdx-ranker-block-"+part+".json")).read_text())
        file=folder/(part+"-probe.npz")
        if digest(file)!=spec["probe_sha256"]:
            raise ValueError(f"Different hosted probe for {part}")
        with np.load(file,allow_pickle=False) as data:
            rows,actual=data["rows"],data["values"]
        arrays={c.file:load_input(spec["split"],c.file) for c in cols}
        with patch.object(loader,"load_input",lambda _s,k,**_kw:arrays[k][rows]):
            expected=loader._inputs_on_device(spec["split"],native,torch.device("cpu")).numpy()
        np.testing.assert_array_equal(actual.view(np.uint16),expected.view(np.uint16))
        checked[part]=len(rows)
    write_json(WORK/"ranker-input-probes.json",dict(checked=checked,parents={p:r["receipt_sha256"] for p,r in ledger.items()}))


def teacher_replay():
    def read(file):
        return json.loads(file.read_text())
    local=WORK/"native-ranker-check"
    cloud_file=WORK/"verified-preparation/ranker_check/fdx-ranker-check.json"
    cloud,reference,gpu=read(cloud_file),read(local/"fdx-ranker-check.json"),read(local/"cuda.json")
    shared=("feeds","candidates","empty_histories","early_matrix_sha256","native_schedules")
    if any(cloud[k]!=reference[k] for k in shared):
        raise ValueError("Hosted diagnostic rows, matrix, holdout or seed schedules differ")
    early=read(Path(__file__).with_name("kaggle-ranker-early-replay.json"))
    if (cloud["early_matrix_sha256"]!=early["matrix_sha256"] or gpu["source_matrix_sha256"]!=early["matrix_sha256"]
            or (gpu["feeds"],gpu["rows"])!=(cloud["feeds"],cloud["candidates"])):
        raise ValueError("Different diagnostic input across the CPU and CUDA runs")
    summaries={}
    for view,record in cloud["models"].items():
        cpu,cuda=reference["models"][view],gpu["models"][view]
        if any(record[k]!=cpu[k] for k in ("columns","batch_fields","input_sha256")):
            raise ValueError(f"Different native ranker batches for {view}")
        common=("steps","saved_after","model_tensors","optimizer_tensors","exploration_batches",
                "cpu_rng_equal","validation_predictions_bit_equal")
        if (any(record[k]!=cpu[k] or record[k]!=cuda[k] for k in common) or not record["cpu_rng_equal"]
                or not record["validation_predictions_bit_equal"] or not cuda["cuda_rng_equal"]):
            raise ValueError(f"Training did not resume equivalently inside each runtime for {view}")
        summaries[view]=dict(columns=record["columns"],batch_fields=len(record["batch_fields"]),
            input_sha256=record["input_sha256"],**{k:record[k] for k in common},
            cuda_rng_equal=cuda["cuda_rng_equal"],selected_step=dict(kaggle_cpu=record["kept_step"],
                local_cpu=cpu["kept_step"],local_cuda=cuda["kept_step"]))
    if set(summaries)!={"teacher_hard_label","teacher_hard_label_popularity_light"}:
        raise ValueError("Incomplete teacher view roster")
    schedules=cloud["native_schedules"]
    lengths={(v["training_feeds"],v["holdout_feeds"],v["steps"],v["steps_per_epoch"]) for v in schedules.values()}
    if len(schedules)!=12 or len(lengths)!=1:
        raise ValueError("Inconsistent full teacher schedules")
    training,held,steps,per_epoch=lengths.pop()
    launch=read(WORK/"native-teacher-check-launch.json")
    proof=dict(kaggle=f"{launch['ref']}/{launch['version']}",receipt_sha256=digest(cloud_file),
        published_source_sha256=launch["source_sha256"],local_cpu_receipt_sha256=digest(local/"fdx-ranker-check.json"),
        local_cuda_receipt_sha256=digest(local/"cuda.json"),cuda_device=gpu["device"],early_matrix_sha256=early["matrix_sha256"],
        feeds=cloud["feeds"],candidate_rows=cloud["candidates"],empty_histories=cloud["empty_histories"],
        schedule_count=len(schedules),distinct_seed_schedules=len({v["plan_sha256"] for v in schedules.values()}),
        steps_per_teacher=steps,steps_per_epoch=per_epoch,training_feeds=training,holdout_feeds=held,
        fully_trained_teachers_in_diagnostic=0,models=summaries)
    write_json(Path(__file__).with_name("kaggle-native-teacher-replay.json"),proof)
    print(f"Verified {len(schedules)} full schedules and native five-step continuations for {len(summaries)} views",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("native","compare","complete-probes","teacher"))
    args=parser.parse_args()
    {"native":native,"compare":compare,"complete-probes":complete_probes,"teacher":teacher_replay}[args.action]()
