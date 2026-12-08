"""Average stochastic full-slate predictions of a fixed FDX without additional training."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from avito_ranker.data.loader import load_split
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_archived_adapters.replay import OUT as ARCHIVE
from ..dec05_history_choice.evaluate import RICH, teacher_members
from ..dec05_native_ft.run import load_eval
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_teacher_gate.student import memory_batch
from ..dec05_teacher_gate.trees import OUT as TREE, matrix
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .evaluate import ANCHOR, OUT, SOURCE

DRAWS=8
NAMES=("deterministic","mean_logit","log_mean_probability","first_half","second_half")
FULL=Path(".cache/target040/fdx-pilot-all")


@torch.inference_mode()
def forecast(split,model,data,dest):
    if all((dest/f"{a}-{split}.npy").exists() for a in NAMES):
        return
    pred={a:np.full(data.n_candidates,np.nan,"f4") for a in NAMES}
    for i,ids in enumerate(data.plan_batches(np.arange(data.n_feeds),2048,24)):
        batch=memory_batch(data.gather(ids),"cuda")
        dense=model.dense_features(batch)
        cm=batch.candidate_mask
        row=batch.candidate_row[cm].cpu().numpy()
        model.eval()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            raw=model(batch,dense)
        pred["deterministic"][row]=raw[cm].cpu().numpy()
        sums=[torch.zeros_like(raw) for _ in range(3)]
        model.train()
        for j in range(DRAWS):
            torch.manual_seed(32917+100003*j+i)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(batch,dense)
            q=torch.softmax(logits.masked_fill(~cm,-torch.inf),dim=1)
            sums[0]+=logits/DRAWS
            sums[1+int(j>=DRAWS//2)]+=q/(DRAWS//2)
        half=sums[1:]
        outputs=(sums[0],(.5*(half[0]+half[1])).clamp_min(1e-30).log(),
                 half[0].clamp_min(1e-30).log(),half[1].clamp_min(1e-30).log())
        for name,value in zip(NAMES[1:],outputs,strict=True):
            pred[name][row]=value[cm].cpu().numpy()
        if (i+1)%256==0:print(split,i+1,"batches",flush=True)
    for k,s in pred.items():
        if not np.isfinite(s).all():raise ValueError("Invalid prediction")
        write_array(dest/f"{k}-{split}.npy",s)
    print("Predicted",split,flush=True)


def report(dest,archive,output=None):
    output=dest if output is None else output
    output.mkdir(exist_ok=True,parents=True)
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    rep={"draws":DRAWS,"share":.125,"source":"historical full train" if archive else "bounded 427302 student",
         "checkpoint":digest(FULL/"fdx.pt" if archive else SOURCE/"selected.pt")}
    if not archive:
        tree=lgb.Booster(model_file=str(TREE/"residual.lgb"))
    for split,tab in (("val",v),("test",t)):
        n=tab["M"].to_numpy()
        predictions={k:np.load(dest/f"{k}-{split}.npy") for k in NAMES}
        stored=np.load(FULL/f"fdx-{split}.npy" if archive else SOURCE/f"early-{split}.npy")
        raw=predictions["deterministic"]
        dist=float(np.mean(np.abs(raw-stored)))
        if dist>.035:raise ValueError(f"Different source scores: {dist}")
        rep[split+"_deterministic_mae"]=dist
        if not archive:
            x,n,native,names,_=matrix(split,tab,teacher_members(split))
            assert names==tree.feature_name()
            residual=zscore(native+tree.predict(x,num_threads=2).astype("f4"),n)-zscore(native,n)
            del x
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            if archive:
                inc=zscore(np.load(ARCHIVE/f"{mode}.npy"),n)
            else:
                inc=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)+.125*zscore(zscore(stored,n),n)+.125*residual
            final=inc+.125*(zscore(predictions["log_mean_probability"],n)-zscore(raw,n))
            if mode=="test":
                rep["submission"]=blend.serialize_submission(output/"submission.parquet",final,kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            all_scores={**predictions,"anchor":inc,"fixed":final}
            per={k:score(n,y,b)[mask] for k,b in all_scores.items()}
            met={}
            for k,b in all_scores.items():
                obs,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],per[k].mean(),rtol=0,atol=2e-10)
                met[k]=obs["held"]
            for a,b in (("log_mean_probability","deterministic"),("log_mean_probability","mean_logit"),("fixed","anchor")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rep[mode],rep["organizer"]=met,sig
    if output!=dest:
        previous=json.loads((dest/"results.json").read_text())
        previous["submission"]["file"]=rep["submission"]["file"]
        if previous!=rep:
            raise ValueError("Rebuilt official metrics or test file differ")
    (output/"results.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"],rep["temporal"],flush=True)


def main(archive):
    dest=OUT/("stochastic-archive" if archive else "stochastic-bounded")
    dest.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    _,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(1.3*(1<<30)/total)
    file=FULL/"fdx.pt" if archive else RICH/"exam-adapted/source.pt"
    state=torch.load(file,map_location="cpu",weights_only=True,mmap=True)
    cfg=RankerConfig.from_dict(state["config"])
    weights=state["model"] if archive else torch.load(SOURCE/"selected.pt",map_location="cpu",weights_only=True,mmap=True)
    model=Ranker(cfg).to("cuda").eval()
    model.load_state_dict(weights)
    if cfg.dropout!=.10 or any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()):
        raise ValueError("Invalid stochastic inference settings")
    bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    for split in ("val","test"):
        data=load_split(split,cfg.view,"cpu",256) if archive else load_eval(split,bare,"cpu")
        forecast(split,model,data,dest)
        del data
    report(dest,archive)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",action="store_true")
    parser.add_argument("--verify",action="store_true",help="Rebuild the parquet and verify saved official metrics and SHA-256 without a GPU")
    options=parser.parse_args()
    if options.verify:
        dest=OUT/("stochastic-archive" if options.archive else "stochastic-bounded")
        report(dest,options.archive,dest/"verified")
    else:
        main(options.archive)
