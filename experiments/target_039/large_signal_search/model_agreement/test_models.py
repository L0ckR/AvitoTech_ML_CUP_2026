"""Apply existing production checkpoints on canonical test keys, without any fitting."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import polars as pl

from .library import KEY, WORK, PROD, sha


def tree():
    from catboost import CatBoostRanker
    from ..all_shards_boost import stage
    original=stage.WORK
    stage.WORK=WORK/"boost"
    stage.WORK.mkdir(exist_ok=True)
    for name in ("projection.npy","features.so"):
        shutil.copyfile(original/name,stage.WORK/name)
    if not (stage.WORK/"test"/"done").exists():
        stage.stage("test")
    root=stage.WORK/"test"
    offset=np.load(root/"offsets.npy")
    f=np.repeat(np.load(root/"feed.npy"),np.diff(offset))
    cb=CatBoostRanker().load_model(str(original/"gpu-all512/ranker.cbm"))
    x=np.load(root/"x.npy",mmap_mode="r")
    s=cb.predict(x,thread_count=3)
    tab=pl.DataFrame({"feed_id":f,"item_id":np.load(root/"item.npy"),"catboost":s.astype("f4")})
    tab.sort(KEY).write_parquet(WORK/"catboost-test.parquet")


def hstu(device):
    import torch
    from ..sequential_transducer import data,adapt,batches,model
    torch.set_num_threads(3)
    dd=torch.device(device)
    d=adapt.Combined("test")
    block=batches.GPUBlock(d,dd)
    bank=torch.tensor(data.vectors("test"),device=dd)
    nn=model.Ranker("hstu").to(dd)
    src=Path("/tmp/avito-sequential-transducer/weights/512/hstu-42-source.pt")
    nn.load_state_dict(torch.load(src,map_location="cpu",weights_only=True),strict=True)
    p=WORK/"hstu-native-test.parquet"
    adapt.export(nn,d,block,bank,dd,p)
    t=pl.read_parquet(p)
    t.select(*KEY,pl.col("score").alias("hstu")).sort(KEY).write_parquet(WORK/"hstu-test.parquet")


def r02():
    from ..cross_source_stack import strong
    strong.WORK=WORK
    seeds=[seed for seed in (42,666,2026) if not (WORK/f"r02-pretrained-{seed}-test.json").is_file()]
    if seeds:
        strong.r02_forward("test",seeds,threads=3)
    frames=[pl.read_parquet(WORK/f"r02-pretrained-{seed}-test.parquet").sort(KEY) for seed in (42,666,2026)]
    assert all(x.select(KEY).equals(frames[0].select(KEY)) for x in frames)
    pred=np.mean([x["score"] for x in frames],axis=0,dtype="f8").astype("f4")
    frames[0].select(KEY).with_columns(pl.Series("r02_source",pred)).write_parquet(WORK/"r02_source-test.parquet")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("tree","hstu","r02"))
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    if a.arm=="tree":tree()
    elif a.arm=="hstu":hstu(a.device)
    else:r02()
