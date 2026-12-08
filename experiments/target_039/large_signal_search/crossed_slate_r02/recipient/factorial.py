"""Independently intervene on the buyer vector and history in the native production ranker."""
import argparse
import json

import numpy as np
import polars as pl
import torch

from neural_model import HistoryRanker
from ....frozen_readout.measure import VAL, FEATURES
from ....observation_model.neural_cache import load_data
from ...shared_assortment.stage import half
from ...sequential_transducer.context_readout.fit import make_baseline
from ...supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,official_scorer
from .score import CHECKPOINT, Replay, Snapshots, forward
from .stage import WORK,HERE


def exchange(recipient,other,columns):
    v,h = dict(other),dict(recipient)
    v["user_embedding"],h["user_embedding"] = recipient["user_embedding"],other["user_embedding"]
    for out,original,opposite in [(v,other,recipient),(h,recipient,other)]:
        feat = original["candidate_features"].clone()
        feat[:,columns] = opposite["candidate_features"][:,columns]
        out["candidate_features"] = feat
    return v,h


def score(batch_size):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.32)
    ck = torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    model = HistoryRanker(**ck["model_params"]).eval().cuda()
    model.load_state_dict(ck["state_dict"])
    data = load_data(VAL,FEATURES,ck)
    keys=["feed_id","item_id"]
    saved=data.keys.join(pl.read_parquet(WORK/"production-logits.parquet"),on=keys,
                         how="left",maintain_order="left",validate="1:1")
    assert saved["own"].null_count()==0
    replay=Replay(data)
    snapshots=Snapshots(pl.read_parquet(WORK/"snapshots.parquet"),np.load(WORK/"vectors.npy",mmap_mode="r"),
                        np.load(WORK/"original-embedding-indices.npy"))
    columns=[j for j,k in enumerate(data.feature_names) if k.startswith(("embedding_cosine","embedding_dot"))]
    assert len(columns)==6
    plan=(data.feeds.select("feed_id").with_row_index("index").join(pl.read_parquet(WORK/"assignments.parquet"),
          on="feed_id",validate="1:m").sort("index","half"))
    all_half=half(replay.keys)
    native=saved["own"].to_numpy()
    sizes=np.diff(data.offsets)
    result={}
    for group in ("matched","sham"):
        jobs=plan.filter(pl.col(group)>=0).select("index","half",group).to_numpy().astype("i8")
        jobs=jobs[np.argsort(sizes[jobs[:,0]],kind="stable")]
        vector=native.copy()
        history=native.copy()
        for first in range(0,len(jobs),batch_size):
            chunk=jobs[first:first+batch_size]
            merged=[]
            for ix,_,doc in chunk:
                owner=data[ix]
                other=replay.features(ix,snapshots.get(doc),snapshots.bank)
                v,h=exchange(owner,other,columns)
                merged.extend([v,h])
            scores=forward(model,merged,"cuda")
            for j,(ix,focal,_) in enumerate(chunk):
                rows=slice(data.offsets[ix],data.offsets[ix+1])
                mask=all_half[rows]==focal
                for channel,output in ((0,vector),(1,history)):
                    raw=scores[2*j+channel]
                    output[rows][mask]=(raw-raw.mean(dtype="f8"))[mask]
        result[group+"_own_vector"]=vector
        result[group+"_own_history"]=history
        print("scored",group,len(jobs),flush=True)
    out=saved.with_columns(*[pl.Series(k,v) for k,v in result.items()]).sort(keys)
    assert np.isfinite(out.select(pl.exclude(keys)).to_numpy()).all()
    out.write_parquet(WORK/"factorial.parquet",compression="zstd")


def evaluate():
    d,b,old,_=make_baseline()
    f,i,y,t,cal=[d[k] for k in ("f","i","y","t","prior")]
    table=pl.read_parquet(WORK/"factorial.parquet")
    np.testing.assert_array_equal(table["feed_id"],f)
    np.testing.assert_array_equal(table["item_id"],i)
    waves={"calibration":cal,"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    judge=official_scorer()
    def measure(scores):
        return {k:assess(scores[m],f[m],i[m],y[m],judge) for k,m in waves.items()}
    incumbent=measure(b)
    def pair(new,ref):
        return {k:dict(compare(new[k],ref[k],y[m]),ndcg=float(new[k]["ndcg"].mean())) for k,m in waves.items()}
    weights, reports, output,axes={},{},{},{}
    own=table["own"].to_numpy().astype("f8")
    own_metrics=measure(own)
    interventions={}
    for group in ("matched","sham"):
        other,v,h=[table[k].to_numpy().astype("f8") for k in (group,group+"_own_vector",group+"_own_history")]
        x=np.column_stack((v-other,h-other,own-v-h+other))
        np.testing.assert_allclose(x.sum(1),own-other,atol=1e-10,rtol=0)
        axes[group]=x
        weights[group]=target_fit(x[old],b[old].astype("f8"),y[old],f[old])
        output[group]=measure((b.astype("f8")+x@weights[group]).astype("f4"))
        reports[group]=pair(output[group],incumbent)
        interventions[group]={k:pair(measure(z),own_metrics) for k,z in (("own_vector_only",v),("own_history_only",h))}
    same=measure((b.astype("f8")+axes["sham"]@weights["matched"]).astype("f4"))
    out=dict(weights={k:v.tolist() for k,v in weights.items()},direct=reports,
             selected={k:(reports[k] if reports[k]["calibration"]["delta"]>0 else pair(incumbent,incumbent)) for k in reports},
             matched_vs_sham=pair(output["matched"],output["sham"]),matched_vs_sham_same_weight=pair(output["matched"],same),
             stand_alone_intervention_vs_own=interventions)
    (HERE/"factorial-results.json").write_text(json.dumps(out,indent=2)+"\n")
    print({k:{w:z["delta"] for w,z in r.items()} for k,r in reports.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["score","evaluate"])
    cli.add_argument("--batch",type=int,default=7)
    args=cli.parse_args()
    if args.action=="score":
        score(args.batch)
    else:
        evaluate()
