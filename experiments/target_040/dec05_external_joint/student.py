"""Transfer supplied test ranks into a bounded native student on disjoint buyers."""
import argparse
import hashlib
import json
import time

import numpy as np
import torch
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.training.loss import listwise_loss
from avito_ranker.training.predict import predict

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import NATIVE
from ..dec05_native_ft.run import load_eval, score as staged_score
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .fit import DONORS, targets

OUT = NATIVE.parent / "dec05_external_joint/bounded-student"
PARENT = NATIVE / "distilled/exam-student"
ANCHOR = NATIVE.parent / "dec05_teacher_gate/offset-pool"
ARMS = ("self","donor","shuffled")
SEED = 1205817


def fit_arm(model, state, data, target, train_order, arm):
    model.load_state_dict(state["model"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(),lr=4e-5,weight_decay=.01)
    q = torch.from_numpy(target)
    for step,batch_ids in enumerate(train_order):
        torch.manual_seed(SEED+100+step)
        opt.zero_grad(set_to_none=True)
        for part in np.array_split(batch_ids,4):
            b=data.gather(part)
            with torch.autocast("cpu",dtype=torch.bfloat16):
                logits=model(b)
            labels=q[b.candidate_row].masked_fill(~b.candidate_mask,0)
            loss=listwise_loss(logits.float(),labels,b.candidate_mask,32)
            loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not norm.isfinite().item(): raise ValueError("Nonfinite transfer gradient")
        opt.step()
        if (step+1)%32==0: print(arm,step+1,len(train_order),flush=True)


def main(gpu_inference=False):
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True,parents=True)
    val, vg, labels, test, keys, masks, _ = split_data()
    u, f, n = [val[k].to_numpy() for k in ("user_id","feed_id","M")]
    ut, ft, nt = [test[k].to_numpy() for k in ("user_id","feed_id","M")]
    gt = np.repeat(np.arange(len(nt)),nt)
    y = labels["target"].to_numpy()
    own = np.load(PARENT/"source-test.npy")
    soft, eligible = targets(own,test,nt,gt)
    if np.isin(ut[eligible],u[u>0]).any(): raise ValueError("Held validation buyer in pseudo-target split")
    ids = np.sort(np.random.default_rng(SEED).choice(np.flatnonzero(eligible),4096,replace=False))
    buyer = np.where(ut>0,ut,-1-ft.astype("i8"))
    seen = np.isin(buyer,buyer[ids])
    state = torch.load(PARENT/"source.pt",weights_only=True,map_location="cpu",mmap=True)
    cfg = RankerConfig.from_dict(state["config"])
    bare = InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    if state["record"]["source_train_feeds"]!=427302 or len(cfg.view.columns)!=28:
        raise ValueError("Unexpected student initialization")
    design = {"source_sha":digest(PARENT/"source.pt"),"external_targets_sha":digest(DONORS/"donors.npy"),
              "feeds":len(ids),"test_feeds_excluded_from_transfer":int(seen.sum()),"fit_feed_id_sha":
              hashlib.sha256(ft[ids].astype("<i8").tobytes()).hexdigest(),
              "seed":SEED,"soft_targets":"rank disagreement at parent logit scale","steps":128}
    print("Transfer design",design,flush=True)
    model = Ranker(cfg)
    if gpu_inference:
        _,total=torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction((1<<30)/total)
    suffix="-gpu" if gpu_inference else ""
    def forecast(model,data):
        if not gpu_inference:
            return predict(model,data,max_candidates=8192,max_feeds=128)
        while torch.cuda.mem_get_info()[0]<2*(1<<30):
            time.sleep(8)
        # Train every arm on CPU with the same kernels and RNG. Stream one
        # inference minibatch at a time from the original host-resident split.
        net=Ranker(cfg).to("cuda").eval()
        net.load_state_dict(model.state_dict())
        values=staged_score(net,data)
        del net
        torch.cuda.empty_cache()
        return values
    data = load_eval("test",bare,"cpu")
    if data.view!=cfg.view: raise ValueError("Mismatched bounded features")
    train_order = np.random.default_rng(SEED+1).permutation(ids).reshape(-1,32)
    for arm in ARMS:
        file = OUT/f"{arm}.pt"
        if file.is_file():
            saved=torch.load(file,map_location="cpu",weights_only=True,mmap=True)
            if saved["design"]!=design: raise ValueError("Cached model uses different teacher inputs")
            model.load_state_dict(saved["model"])
        else:
            fit_arm(model,state,data,soft[arm],train_order,arm)
            p=file.with_suffix(".pending")
            torch.save({"design":design,"model":model.state_dict()},p)
            p.replace(file)
        if not (OUT/f"{arm}{suffix}-test.npy").is_file():
            pred=forecast(model,data)
            write_array(OUT/f"{arm}{suffix}-test.npy",pred)
            print("Forecast test",arm,flush=True)
    del data
    data=load_eval("val",bare,"cpu")
    for arm in ARMS:
        if not (OUT/f"{arm}{suffix}-val.npy").is_file():
            model.load_state_dict(torch.load(OUT/f"{arm}.pt",map_location="cpu",weights_only=True,mmap=True)["model"])
            write_array(OUT/f"{arm}{suffix}-val.npy",forecast(model,data))
            print("Forecast val",arm,flush=True)
    result={"protocol":design,"inference":"cuda" if gpu_inference else "cpu"}
    for mode in ("oof","temporal","test"):
        split="test" if mode=="test" else "val"
        sizes=nt if split=="test" else n
        inc=zscore(np.load(ANCHOR/f"{mode}.npy"),sizes)
        values={a:zscore(np.load(OUT/f"{a}{suffix}-{split}.npy"),sizes) for a in ARMS}
        delta=values["donor"]-values["self"]
        if split=="test":
            # Every tested buyer who provided pseudo targets keeps the incumbent's order.
            delta[seen[gt]]=0
        values["fixed"]=inc+.25*delta
        if split=="test":
            result["submission"]=blend.serialize_submission(OUT/"submission.parquet",values["fixed"],keys,blend.TEMPLATE)
            result["test_changes"]=blend.test_changes(values["fixed"],inc,gt,sizes,keys[:,1])
            break
        values["anchor"]=inc
        values["source"]=np.load(PARENT/"source-val.npy")
        mask=masks["all" if mode=="oof" else "late"]
        per={k:score(sizes,y,v)[mask] for k,v in values.items()}
        stats={}
        for name,v in values.items():
            obs,sig=scores.official_report(labels,v,val,vg,{"held":mask})
            np.testing.assert_allclose(obs["held"],per[name].mean(),atol=2e-10,rtol=0)
            stats[name]=obs["held"]
        for a,b in (("donor","self"),("donor","shuffled"),("donor","source"),("fixed","anchor")):
            stats[f"{a}_minus_{b}"]=blend.pair(per[a],per[b],u[mask],f[mask])
        result[mode]=stats
        result["organizer"]=sig
        print(mode,stats,flush=True)
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-inference",action="store_true")
    main(parser.parse_args().gpu_inference)
