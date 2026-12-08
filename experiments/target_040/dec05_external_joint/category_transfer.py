"""Use teacher category probabilities while preserving the student's odds within each category."""
import hashlib
import json
import time

import numpy as np
import torch
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from scipy.special import ndtri

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_scores
from ..dec05_native_ft.run import load_eval,score as staged_score
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .fit import DONORS,softmax,targets
from .student import ANCHOR,OUT as CONTROL,PARENT,SEED,fit_arm

OUT=CONTROL.parent/"category-transfer"
ARMS=("native_categories","external_categories")


def category_mass(own,teacher,group,g,n):
    a=np.bincount(group,weights=own)
    b=np.bincount(group,weights=teacher)
    target=(own*(b/a)[group]).astype("f4")
    np.testing.assert_allclose(np.bincount(group,weights=target),b,rtol=3e-6,atol=2e-8)
    np.testing.assert_allclose(np.bincount(g,weights=target),np.ones(len(n)),rtol=0,atol=1e-6)
    if not np.isfinite(target).all():raise ValueError("Invalid group probabilities")
    return target


def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True,parents=True)
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    ut,ft,n=(t[k].to_numpy() for k in ("user_id","feed_id","M"))
    gt=np.repeat(np.arange(len(n)),n)
    off=n.cumsum()-n
    own=np.load(PARENT/"source-test.npy")
    with np.load(DONORS/"test-buyer-partition.npz") as sp:
        np.testing.assert_array_equal(ft,sp["feed_id"])
        eligible=sp["train"]
    allowed=np.flatnonzero(eligible)
    ids=np.sort(np.random.default_rng(SEED).choice(allowed,4096,replace=False))
    buyer=np.where(ut>0,ut,-1-ft.astype("i8"))
    seen=np.isin(buyer,buyer[ids])
    rec=json.loads((CONTROL/"results.json").read_text())
    design=rec["protocol"]
    if hashlib.sha256(ft[ids].astype("<i8").tobytes()).hexdigest()!=design["fit_feed_id_sha"] or np.isin(ut[ids],u[u>0]).any():
        raise ValueError("Different proxy training buyers")
    cats=np.load(blend.FLAT/"test/cand_category_id.npy").astype("i8")
    group=np.unique(gt*(int(cats.max())+1)+cats,return_inverse=True)[1]
    scale=np.sqrt(np.add.reduceat((own-(np.add.reduceat(own,off)/n)[gt])**2,off)/n).clip(.05,5.)[gt]
    def ranks(a):return ndtri(((blend.midrank(a,gt)-.5)/n[gt]).clip(1e-5,1-1e-5))
    local=teacher_scores("test",n)
    own_q=softmax(own,n)
    nat=softmax((own+scale*(ranks(local)-ranks(own))).astype("f4"),n)
    category_targets={"native_categories":category_mass(own_q,nat,group,gt,n)}
    ex,allowed2=targets(own,t,n,gt)
    np.testing.assert_array_equal(eligible,allowed2)
    category_targets["external_categories"]=category_mass(own_q,ex["donor"],group,gt,n)
    del ex
    state=torch.load(PARENT/"source.pt",map_location="cpu",weights_only=True,mmap=True)
    cfg=RankerConfig.from_dict(state["config"])
    bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    train_order=np.random.default_rng(SEED+1).permutation(ids).reshape(-1,32)
    result={"start":digest(PARENT/"source.pt"),"same_fit_feeds_sha":design["fit_feed_id_sha"],
            "fit_feeds":len(ids),"test_feeds_excluded":int(seen.sum()),"source_roster":630241,
            "native_teacher":"six bounded source teachers","external_teacher_sha":design["external_targets_sha"],
            "fixed_weight":.25,"target_sha":{a:hashlib.sha256(q.tobytes()).hexdigest() for a,q in category_targets.items()}}
    if result["start"]!=design["source_sha"]:raise ValueError("Wrong student")
    data=load_eval("test",bare,"cpu")
    for arm,q in category_targets.items():
        path=OUT/f"{arm}.pt"
        if not path.exists():
            net=Ranker(cfg)
            fit_arm(net,state,data,q,train_order,arm)
            tmp=path.with_suffix(".pending")
            torch.save({"protocol":result,"model":net.state_dict()},tmp)
            tmp.replace(path)
    _,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction((1<<30)/total)
    for split in ("test","val"):
        if split=="val":
            del data
            data=load_eval("val",bare,"cpu")
        for arm in ARMS:
            path=OUT/f"{arm}-{split}.npy"
            if path.exists():continue
            while torch.cuda.mem_get_info()[0]<2*(1<<30):time.sleep(8)
            saved=torch.load(OUT/f"{arm}.pt",map_location="cpu",weights_only=True,mmap=True)
            if saved["protocol"]!=result:raise ValueError("Incompatible checkpoint")
            net=Ranker(cfg).to("cuda").eval()
            net.load_state_dict(saved["model"])
            write_array(path,staged_score(net,data))
            del net
            torch.cuda.empty_cache()
            print("Forecast",arm,split,flush=True)
    for mode in ("oof","temporal","test"):
        split="test" if mode=="test" else "val"
        size=n if mode=="test" else v["M"].to_numpy()
        inc=zscore(np.load(ANCHOR/f"{mode}.npy"),size)
        values={a:zscore(np.load(OUT/f"{a}-{split}.npy"),size) for a in ARMS}
        values.update({a:zscore(np.load(CONTROL/f"{a}-gpu-{split}.npy"),size) for a in ("self","donor","shuffled")})
        for a in ARMS:
            delta=values[a]-values["self"]
            if split=="test":delta[seen[gt]]=0
            values[a+"_fixed"]=inc+.25*delta
        if mode=="test":
            result["submissions"]={a:blend.serialize_submission(OUT/f"{a}.parquet",values[a+"_fixed"],kt,blend.TEMPLATE) for a in ARMS}
            break
        sel=masks["all" if mode=="oof" else "late"]
        values["anchor"]=inc
        per={a:score(size,y,z)[sel] for a,z in values.items()}
        vals={}
        for a,z in values.items():
            obs,sig=scores.official_report(labels,z,v,g,{"held":sel})
            np.testing.assert_allclose(obs["held"],per[a].mean(),rtol=0,atol=2e-10)
            vals[a]=obs["held"]
        for a,b in (("native_categories","self"),("external_categories","donor"),("external_categories","native_categories"),
                    ("native_categories_fixed","anchor"),("external_categories_fixed","anchor")):
            vals[a+"_minus_"+b]=blend.pair(per[a],per[b],u[sel],f[sel])
        result[mode],result["organizer"]=vals,sig
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["oof"],result["temporal"],flush=True)


if __name__=="__main__":
    main()
