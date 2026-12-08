"""Choose the student checkpoint on chronologically split held source buyers with exploration-like feeds."""
import argparse
import json

import lightgbm as lgb
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView

from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_readout.ridge import digest as file_hash, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_ft.run import score as predict
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR, SOURCE
from ..dec05_teacher_gate.trees import OUT as TREE, matrix
from ..fdx_pilot import blend
from ..fdx_pilot.large_subset import compact_subset
from .panel import NATIVE, OUT, digest

DEST = OUT / "source-checkpoints"
STUDENT = NATIVE / "distilled/exam-student"
FILES = {"early": SOURCE / "selected.pt", "swa": STUDENT / "swa.pt", "source": STUDENT / "source.pt"}


def cells(tab):
    size=np.digitize(tab["M"].to_numpy(), [12,25,50,80,120,190,250])
    history=np.digitize(tab["H"].to_numpy(), [1,8,32,128])
    return (size*5+history)*2+(tab["user_id"].to_numpy()>0)


def matched_draw(ids, train_cell, target_cell, prob, count):
    demand=np.bincount(target_cell,minlength=80)/len(target_cell)
    capacity=np.bincount(train_cell[ids],minlength=80)
    quota=np.minimum(np.floor(demand*count).astype("i8"),capacity)
    while quota.sum()<count:
        gap=np.where(quota<capacity,demand*count-quota,-np.inf)
        quota[np.argmax(gap)]+=1
    chosen=[]
    for code in np.flatnonzero(quota):
        ix=ids[train_cell[ids]==code]
        chosen.append(ix[np.argsort(-prob[ix],kind="stable")[:quota[code]]])
    take=np.concatenate(chosen)
    actual=np.bincount(train_cell[take],minlength=80)/count
    return take,float(np.abs(actual-demand).sum()/2)


def ensemble(members,n):
    out={**members}
    z=[zscore(members[k],n) for k in FILES]
    out["mean_z"]=np.mean(z,axis=0)
    off=n.cumsum()-n
    group=np.repeat(np.arange(len(n)),n)
    ps=[]
    for raw in members.values():
        p=np.exp(raw-np.maximum.reduceat(raw,off)[group])
        ps.append(p/np.add.reduceat(p,off)[group])
    out["mean_probability"]=np.log(np.maximum(np.mean(ps,axis=0),1e-30))
    return out


def select(dest=DEST,matched=False):
    tab = read_feeds("train")
    uid, ts = (tab[k].to_numpy() for k in ("user_id", "timestamp"))
    used = np.load(NATIVE / "distilled/source-fidx.npy")
    with np.load(NATIVE / "panel-context-gaps.npz") as p:
        roster, prob = p["roster"], p["prob"]
    prohibited = np.concatenate([uid[used], *(read_feeds(s)["user_id"].to_numpy() for s in ("val", "test"))])
    ok = ~np.isin(uid[roster], prohibited[prohibited > 0]) & ~np.isin(roster, used)
    if len(used) != 427302 or len(roster) != 630241:
        raise ValueError("Unexpected student or parent training panel")
    boundary = np.median(ts[roster[ok]])
    earlier = ts[roster] < boundary
    shared = np.intersect1d(uid[roster[ok & earlier]], uid[roster[ok & ~earlier]])
    ok &= ~np.isin(uid[roster], shared[shared > 0])
    # Deliberately favor production feeds likely to be randomized. Break ties with seeded noise.
    rng = np.random.default_rng(535321)
    arms = []
    distances = []
    if matched:
        train_cell, target_cell = cells(tab)[roster], cells(read_feeds("test"))
    for side in (earlier, ~earlier):
        ids = rng.permutation(np.flatnonzero(ok & side))
        if matched:
            take,tv = matched_draw(ids,train_cell,target_cell,prob,4096)
            distances.append(tv)
        else:
            take = ids[np.argsort(-prob[ids], kind="stable")[:4096]]
        arms.append(np.sort(roster[take]))
    subset = np.sort(np.concatenate(arms))
    if len(np.unique(subset)) != 8192:
        raise ValueError("Unexpected source panel size")
    config = RankerConfig.from_dict(torch.load(FILES["source"], map_location="cpu", weights_only=True)["config"])
    bare = InputView(tuple(c for c in config.view.columns if c.file.startswith("ctx_")))
    data = compact_subset(tab, subset, bare, "cpu", 256, scattered=True)
    attach("train", data, bare, subset)
    if data.view != config.view:
        raise ValueError("Unexpected source features")
    m = Ranker(config).eval()
    book = {"checkpoints": {k: file_hash(v) for k,v in FILES.items()}, "dev": {}, "forward": {},
            "source_sha": digest(roster), "student_train_sha": digest(used), "slates_per_wave": 4096,
            "source_ids_sha": [digest(a) for a in arms], "time_boundary": float(boundary),
            "exploration_min": [float(prob[np.searchsorted(roster,a)].min()) for a in arms],
            "scope": "New feeds and known buyers for the student and native FDX. E125 soft-label teachers had trained on the common panel."}
    if matched:
        book.update(match="Joint size, history length and login cells against unlabeled test",
                    total_variation_from_test=distances, mean_lengths=[float(tab["M"].to_numpy()[a].mean()) for a in arms])
    raw={}
    for key, path in FILES.items():
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        m.load_state_dict(state.get("model", state))
        raw[key]=predict(m,data)
    for key, prediction in (ensemble(raw,data.feed_sizes) if matched else raw).items():
        val = score(data.feed_sizes, data.targets, prediction)
        for field, a in zip(("dev","forward"), arms, strict=True):
            book[field][key] = float(val[np.searchsorted(subset,a)].mean())
        print(key, book["dev"][key], book["forward"][key], flush=True)
    book["selected"] = max(book["dev"],key=book["dev"].get)
    (dest/"selection.json").write_text(json.dumps(book, indent=2)+"\n")
    return book


def report(selection,dest=DEST,matched=False):
    tree = lgb.Booster(model_file=str(TREE/"residual.lgb"))
    parent = json.loads((TREE/"verified/receipt.json").read_text())
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    rep={"selection": selection, "student_share": .125}
    names = ("early", selection["selected"])
    for split,tab in (("val",v),("test",t)):
        x,n,native,fields,rows=matrix(split,tab,teacher_members(split))
        np.testing.assert_array_equal(rows,np.arange(len(rows)))
        if tree.feature_name()!=fields or file_hash(TREE/"residual.lgb")!=parent["model_sha"]:
            raise ValueError("Unexpected residual tree")
        delta=zscore(native+tree.predict(x,num_threads=2).astype("f4"),n)-zscore(native,n)
        del x
        read_keys=FILES if matched else names
        raw={k:np.load((SOURCE if k=="early" else STUDENT)/f"{k}-{split}.npy") for k in read_keys}
        if matched:
            raw=ensemble(raw,n)
        pred={k:zscore(zscore(raw[k],n),n) for k in names}
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            shared=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)
            values={k:shared+.125*p+.125*delta for k,p in pred.items()}
            key=selection["selected"]
            if mode=="test":
                rep["submission"]=blend.serialize_submission(dest/"submission.parquet",values[key],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            pv={k:score(n,y,b)[mask] for k,b in values.items()}
            met={}
            for k,b in values.items():
                obs,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],pv[k].mean(),rtol=0,atol=2e-10)
                met[k]=obs["held"]
            np.testing.assert_allclose(met["early"],parent[mode]["ndcg"],rtol=0,atol=2e-10)
            met["candidate_minus_incumbent"]=blend.pair(pv[key],pv["early"],u[mask],f[mask])
            rep[mode],rep["organizer"]=met,sig
    out=dest/"results.json"
    if out.exists() and json.loads(out.read_text())!=rep:
        raise ValueError("Rebuilt result differs from the original release")
    out.write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"],rep["temporal"],rep["submission"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-test",action="store_true")
    matched=parser.parse_args().match_test
    dest=OUT/"matched-checkpoints" if matched else DEST
    dest.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    result=dest/"selection.json"
    selection=json.loads(result.read_text()) if result.exists() else select(dest,matched)
    report(selection,dest,matched)
