"""Check the personalization gap using exactly one historical buyer throughout each feed."""
import json

import numpy as np
import polars as pl
import torch

from neural_model import HistoryRanker
from ....frozen_readout.measure import VAL, FEATURES
from ....observation_model.neural_cache import load_data
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, official_scorer
from .stage import HERE, WORK
from .score import Snapshots, Replay, CHECKPOINT, forward


def main():
    torch.set_num_threads(4)
    ck=torch.load(CHECKPOINT,weights_only=True,map_location="cpu")
    model=HistoryRanker(**ck["model_params"]).eval()
    model.load_state_dict(ck["state_dict"])
    d=load_data(VAL,FEATURES,ck)
    replay=Replay(d)
    donor=Snapshots(pl.read_parquet(WORK/"snapshots.parquet"),np.load(WORK/"vectors.npy",mmap_mode="r"),
                    np.load(WORK/"original-embedding-indices.npy"))
    # This audit uses a single consistent donor selected with the opposite half
    # of the first hash bucket. Its predictions are never fitted or released.
    plan=(pl.read_parquet(WORK/"assignments.parquet").filter(pl.col("matched")>=0)
          .sort("feed_id","half").unique("feed_id",keep="first"))
    feeds=d.feeds.with_row_index("idx").filter(pl.col("timestamp")>FIT_END).join(plan,on="feed_id",how="left")
    pieces={}
    judge=official_scorer()
    for label,cohort,n in (("early",feeds.filter(pl.col("timestamp")<=TUNE_END),2069),
                           ("late",feeds.filter(pl.col("timestamp")>TUNE_END),4811)):
        assert len(cohort)==n
        chosen=(cohort.sort(pl.col("feed_id").hash(seed=145921)).head(768).sort("idx"))
        parts=[]
        for ix,matched,sham in chosen.select("idx","matched","sham").iter_rows():
            original=d[ix]
            samples=[original]
            for doc in (matched,sham):
                samples.append(original if doc is None else replay.features(ix,donor.get(doc),donor.bank))
            pred=forward(model,samples,"cpu")
            rows=slice(d.offsets[ix],d.offsets[ix+1])
            keys=d.keys[rows.start:rows.stop]
            parts.append(keys.with_columns(pl.Series("target",d.targets[rows].numpy().astype("i1")),
                         *[pl.Series(k,v) for k,v in zip(("own","matched","sham"),pred)]))
        z=pl.concat(parts).sort("feed_id","item_id")
        f,i,y=[z[k].to_numpy() for k in ("feed_id","item_id","target")]
        pieces[label]={k:float(assess(z[k].to_numpy(),f,i,y,judge)["ndcg"].mean()) for k in ("own","matched","sham")}
        pieces[label].update(sampled_feeds=len(chosen),with_real_donor=len(chosen)-chosen["matched"].null_count())
    (HERE/"single-recipient.json").write_text(json.dumps(pieces,indent=2)+"\n")
    print(pieces,flush=True)


if __name__=="__main__":
    main()
