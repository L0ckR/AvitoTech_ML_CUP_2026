"""Replay three SID checkpoints on one raw shard; compare to independent Kaggle output."""
import json
from pathlib import Path
import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader,Subset
from .sid import ASSET,MODELS,PREP,WORK,NextSIDRanker,load_assets,load_data,sid_collate,wrap_sid_data
from .library import KEY,HERE,read

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    root=Path("/tmp/avito-model-plan/real_val")
    models=[]
    for seed,state in ((42,"warm"),(666,"warm"),(42,"model")):
        ck=torch.load(MODELS/f"seed-{seed}"/f"{state}.pt",map_location="cpu",weights_only=True)
        m=NextSIDRanker(**ck["model_params"]);m.load_state_dict(ck["state_dict"]);models.append(m.eval())
    files=[sorted((root/"impressions").glob("*.parquet"))[37]]
    ds=wrap_sid_data(load_data(root,PREP/"prep-r01-output/features/val",ck,files),"semantic",load_assets(ASSET),files)
    take=np.flatnonzero(ds.feeds["timestamp"].to_numpy()>1790110848)[::3]
    out=[]
    for h in DataLoader(Subset(ds,take.tolist()),batch_size=12,collate_fn=sid_collate):
        out.append(np.stack([m(h)[~h["candidate_padding"]].numpy() for m in models],axis=1))
    scores=np.concatenate(out)
    rows=np.concatenate([np.arange(ds.offsets[g],ds.offsets[g+1]) for g in take])
    keys=ds.keys[rows].select(KEY)
    t=keys.with_columns(pl.Series("warm",scores[:,:2].mean(1,dtype="f8").astype("f4")),pl.Series("adapted",scores[:,2])).sort(KEY)
    compare={}
    for c,file,col in (("warm",WORK/"sid-warm-val.parquet","sid_warm"),("adapted",MODELS/"seed-42/validation_predictions.parquet","score")):
        other=pl.read_parquet(file,columns=[*KEY,col])
        other=other.join(t.select(KEY).cast(other.select(KEY).schema),on=KEY,how="semi").sort(KEY)
        assert other.select(KEY).cast(t.select(KEY).schema).equals(t.select(KEY))
        delta=(t[c].to_numpy().astype("f8")-other[col].to_numpy())
        compare[c]={"max":float(np.max(np.abs(delta))),"rms":float(np.sqrt(np.mean(delta**2)))}
    assert compare["warm"]["max"]<1e-4 and compare["adapted"]["max"]<.005
    source=np.concatenate([np.load(path) for path in sorted(Path("/tmp/avito-sequential-transducer/train").glob("*/timestamp.npy"))])
    official=int(np.load("/tmp/avito-metric-policy/data.npz")["t"].min()); assert source.max()<official
    doc={"shard":files[0].name,"feeds":len(take),"rows":len(t),"error":compare,
         "historical_production_feeds":len(source),"latest_production_timestamp":int(source.max()),"first_official_timestamp":official}
    (HERE/"replay.json").write_text(json.dumps(doc,indent=2)+"\n")
    print(doc)
if __name__=="__main__":main()
