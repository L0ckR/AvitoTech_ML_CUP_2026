"""Align the issued in-house predictors to the released encoder/ranker candidate order."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_flat
from avito_ranker.ensemble.feeds import load_feed_index
from avito_ranker.metrics import ndcg_per_feed

from .. import validation
from ..fdx16p20.configure import CACHE, PROJECT
from ..fdx16p20.kaggle_inputs import write_json
from ..fdx16p20.storage import digest


HERE=Path(__file__).resolve().parent
GRAPH=HERE.parent/"full_graph"
PUBLIC={"lambdamart":GRAPH/"public-lambdamart-testmix-graph512-student64.json",
        "neural":GRAPH/"public-mixture-graph512-student64.json",
        "publicbest50_neural50":HERE/"public-ods-rank-blend-best50-neural50.json"}
VALIDATION={"lambdamart":GRAPH/"official-tree-mixture-544-graph-student64-target-mix.json",
            "neural":GRAPH/"official-slate-mixture-544-graph-student64.json"}


def prepare():
    output=CACHE/"fdx-parent-scores"
    output.mkdir(exist_ok=True)
    report={}
    for split,sources in (("val",VALIDATION),("test",PUBLIC)):
        index=load_feed_index(split)
        groups=index.table["feed_id"].to_numpy()
        ids=pl.DataFrame(dict(feed_id=np.repeat(groups,index.sizes),item_id=read_flat(split,"cand_item_id")))
        if ids.is_duplicated().any():
            raise ValueError(f"Duplicate FDX candidate keys on {split}")
        fingerprint=hashlib.sha256(ids.to_numpy(order="c").astype("<i4",copy=False).tobytes()).hexdigest()
        record=dict(rows=index.n_rows,feeds=index.n_feeds,candidate_keys_sha256=fingerprint,models={})
        if split=="val":
            labels=read_flat(split,"cand_target")
            ts=index.table["timestamp"].to_numpy()
            masks={"all":np.ones(len(ts),bool),"early":(ts>validation.FIT_END)&(ts<=validation.TUNE_END),
                   "late":ts>validation.TUNE_END}
        for name,receipt in sources.items():
            meta=json.loads(receipt.read_text())
            file=PROJECT/meta["scores"] if split=="val" else GRAPH/meta["filename"]
            sha=digest(file)
            if split=="test" and not sha==meta["downloaded_ods_sha256"]==meta["local_sha256"]:
                raise ValueError(f"Different {name} submission from the one scored by ODS")
            frame=pl.read_parquet(file,columns=[*validation.KEYS,"score"])
            if frame.height!=ids.height or frame["score"].dtype!=pl.Float32:
                raise ValueError(f"Invalid {name} parent on {split}")
            matched=ids.join(frame,on=validation.KEYS,how="left",validate="1:1",maintain_order="left")
            if matched["score"].null_count() or not matched["score"].is_finite().all():
                raise ValueError(f"Unmatched {name} candidates on {split}")
            scores=matched["score"].to_numpy()
            entry=dict(source_sha256=sha,same_input_order=frame.select(validation.KEYS).equals(ids))
            if split=="val":
                values=ndcg_per_feed(scores,labels,index.offsets,index.sizes)
                entry["ndcg"]={k:float(values[mask].mean()) for k,mask in masks.items()}
                for k,v in entry["ndcg"].items():
                    np.testing.assert_allclose(meta["waves"][k]["ndcg"],v,atol=1e-12,rtol=0)
            else:
                entry["public_ndcg"]=meta["public_ndcg"]
            dest=output/f"{name}-{split}.npy"
            with TemporaryDirectory(dir=output) as tmp:
                pending=Path(tmp)/dest.name
                np.save(pending,scores,allow_pickle=False)
                entry["aligned_sha256"]=digest(pending)
                if dest.exists():
                    if digest(dest)!=entry["aligned_sha256"]:
                        raise ValueError(f"An existing aligned parent changed at {dest}")
                else:
                    pending.replace(dest)
            record["models"][name]=entry
        report[split]=record
        print(split,index.n_feeds,index.n_rows,{n:v.get("ndcg",v.get("public_ndcg")) for n,v in record["models"].items()},flush=True)
    write_json(HERE/"fdx-parent-alignment.json",report)


if __name__=="__main__":
    prepare()
