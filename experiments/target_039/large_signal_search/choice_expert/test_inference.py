"""Score every official competition test candidate with both confirmed expert checkpoints."""
import numpy as np
import polars as pl
import torch

from . import data as prep
from .model import ChoiceExpert
from .run import Data, WORK


def main():
    root=prep.RAW_TRAIN.parent/"test"
    packed=prep.validation(root,labeled=False)
    assert "target" not in packed
    prep.write(WORK/"test.npz",packed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    data=Data(WORK/"test.npz",root,device)
    d=data.d
    offsets=d["offset"].astype(np.int64)
    n=np.diff(offsets)
    f=np.repeat(d["feed"],n)
    keys=pl.DataFrame({"feed_id":f,"item_id":d["item"]})
    template=pl.read_parquet(root/"sample_submission.parquet",columns=keys.columns).sort(keys.columns)
    assert keys.equals(template) and len(keys)==2904806
    bysize=np.argsort(n)
    for seed in (42,666):
        model=ChoiceExpert().to(device)
        model.load_state_dict(torch.load(WORK/f"expert-{seed}.pt",map_location=device,weights_only=True))
        model.eval()
        result=np.zeros((len(f),2),np.float32)
        with torch.inference_mode():
            for a in range(0,len(n),48):
                b=bysize[a:a+48]
                col=np.arange(n[b].max())
                valid=col[None,:]<n[b,None]
                ids=np.where(valid,offsets[b,None]+col,0)
                vec,latent=data.item(model,ids)
                cat=data.get("cat",ids).long()
                intrinsic=model.intrinsic(latent,cat,data.get("raw",ids))
                own=model.personal(data.profile(model,b),vec,latent,cat)
                pred=torch.stack((intrinsic+own,intrinsic),dim=2).cpu().numpy()
                result[ids[valid]]=pred[valid]
        assert np.isfinite(result).all()
        tmp=WORK/f"test-predictions-{seed}.partial"
        keys.with_columns(pl.Series("direct",result[:,0]),pl.Series("intrinsic",result[:,1])).write_parquet(tmp)
        tmp.replace(WORK/f"test-predictions-{seed}.parquet")
        print("Validated test keys and expert scores",seed,len(keys),flush=True)


if __name__=="__main__":
    main()
