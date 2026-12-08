"""Choose an expanded-student mixture on withheld source buyers before scoring the official panel."""
import gc
import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView

from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_readout.ridge import score,zscore
from ..dec04_stack import scores
from ..dec05_native_ft.run import score as forecast
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_teacher_gate.bag_buyers import DEST as TREES
from ..fdx_pilot import blend
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array
from .checkpoint import FILES,STUDENT,cells,matched_draw
from .large import DEST as LARGE
from .panel import NATIVE,digest

DEST=LARGE/"held-buyers"
MODEL=("original","seen","fresh")
SEED=83451


def selection():
    tab=read_feeds("train")
    uid,ts=tab["user_id"].to_numpy(),tab["timestamp"].to_numpy()
    old=np.load(NATIVE/"distilled/source-fidx.npy")
    with np.load(LARGE/"paired.npz") as p:used=np.union1d(old,np.r_[p["seen"],p["fresh"],p["calibration"]])
    with np.load(NATIVE/"panel-context-gaps.npz") as p:roster,pr=p["roster"],p["prob"]
    avoid=np.r_[uid[used],*(read_feeds(s)["user_id"].to_numpy() for s in ("val","test"))]
    keep=~np.isin(roster,used)&~np.isin(uid[roster],avoid[avoid>0])
    middle=np.median(ts[roster[keep]])
    first=ts[roster]<middle
    crosses=np.intersect1d(uid[roster[keep&first]],uid[roster[keep&~first]])
    keep&=~np.isin(uid[roster],crosses[crosses>0])
    c,tc=cells(tab)[roster],cells(read_feeds("test"))
    rng=np.random.default_rng(SEED)
    arm=[];dist=[]
    for side in (first,~first):
        order=rng.permutation(np.flatnonzero(keep&side))
        take,tv=matched_draw(order,c,tc,pr,4096)
        arm.append(np.sort(roster[take]));dist.append(tv)
    if len(np.unique(np.r_[*arm]))!=8192 or np.isin(used,np.r_[*arm]).any():raise ValueError("Source hold overlap")
    if np.isin(uid[arm[0]][uid[arm[0]]>0],uid[arm[1]]).any():raise ValueError("Source buyer crosses waves")
    rec={"eligible":int(keep.sum()),"fit_union":len(used),"source_utc_split":float(middle),"source_sha":digest(roster),
         "fit_union_sha":digest(used),"waves":[digest(a) for a in arm],"tv_from_test":dist,
         "note":"No direct supervised source feed or known buyer shared with the three students. E125 soft teachers saw the common roster."}
    mask=DEST/"panel.json"
    if mask.exists() and json.loads(mask.read_text())!=rec:raise ValueError("Unexpected held panel")
    np.savez(DEST/"held.npz",dev=arm[0],confirmation=arm[1])
    mask.write_text(json.dumps(rec,indent=2)+"\n")
    return tab,arm,rec


def choose():
    tab,arm,rec=selection()
    ids=np.sort(np.r_[*arm])
    ck=torch.load(FILES["source"],map_location="cpu",weights_only=True,mmap=True)
    cfg=RankerConfig.from_dict(ck["config"])
    bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    d=compact_subset(tab,ids,bare,"cpu",256,scattered=True)
    attach("train",d,bare,ids)
    if d.view!=cfg.view:raise ValueError("Different source view")
    net=Ranker(cfg).cuda().eval()
    p=[]
    for name in MODEL:
        storage=DEST/f"{name}.npy"
        if not storage.exists():
            path=FILES["source"] if name=="original" else LARGE/f"{name}.pt"
            state=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
            net.load_state_dict(state.get("model",state))
            write_array(storage,forecast(net,d,ids=None))
        p.append(zscore(np.load(storage),d.feed_sizes))
    y=d.targets;n=d.feed_sizes
    a,b=(np.searchsorted(ids,s) for s in arm)
    candidates=[];dev=[]
    for fresh in range(5):
        for seen in range(5-fresh):
            w=np.array([4-fresh-seen,seen,fresh])/4
            pred=w[0]*p[0]+w[1]*p[1]+w[2]*p[2]
            v=score(n,y,pred)
            candidates.append(w.tolist());dev.append(float(v[a].mean()))
    best=int(np.argmax(dev));w=candidates[best]
    def per(weight):return score(n,y,weight[0]*p[0]+weight[1]*p[1]+weight[2]*p[2])
    selected=per(w);origin=per([1,0,0]);user=tab["user_id"].to_numpy()[ids];feed=tab["feed_id"].to_numpy()[ids]
    rec.update(candidates=candidates,dev=dev,selected=w,confirmation=float(selected[b].mean()),previous=float(origin[b].mean()),
               confirmation_difference=blend.pair(selected[b],origin[b],user[b],feed[b]))
    (DEST/"selection.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    return rec


def evaluate(rec):
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    parent=json.loads((TREES/"all-seeds/results.json").read_text())
    rep={"selection":rec,"transfer_weight":.125}
    for split,tab in (("val",v),("test",t)):
        n=tab["M"].to_numpy()
        pp=[zscore(np.load(STUDENT/f"source-{split}.npy" if name=="original" else LARGE/f"{name}-{split}.npy"),n) for name in MODEL]
        w=rec["selected"]
        pred=w[0]*pp[0]+w[1]*pp[1]+w[2]*pp[2]
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=np.load(TREES/f"all-seeds/{mode}.npy")
            vals={"source_selected":pred,"original":pp[0],"parent":inc,"fixed":inc+.125*(pred-pp[0])}
            if split=="test":
                rep["submission"]=blend.serialize_submission(DEST/"submission.parquet",vals["fixed"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            per={k:score(n,y,arr)[mask] for k,arr in vals.items()}
            met={}
            for name,arr in vals.items():
                org,sig=scores.official_report(labels,arr,v,g,{"held":mask})
                np.testing.assert_allclose(per[name].mean(),org["held"],rtol=0.,atol=2e-10)
                met[name]=org["held"]
            np.testing.assert_allclose(met["parent"],parent[mode]["ndcg"],atol=2e-10,rtol=0.)
            for k,b in (("source_selected","original"),("fixed","parent")):met[k+"_minus_"+b]=blend.pair(per[k],per[b],u[mask],f[mask])
            rep[mode]=met
            rep["organizer"]=sig
    (DEST/"results.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rec["selected"],rep["oof"]["fixed"],rep["temporal"]["fixed"],flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-only",action="store_true")
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    if args.panel_only:selection()
    else:
        torch.set_num_threads(1)
        _,total=torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(1.2*(1<<30)/total)
        rec=choose()
        gc.collect()
        torch.cuda.empty_cache()
        evaluate(rec)
