"""Use four held-out native teachers' disagreement to choose source slates for equal-cost ranking runs."""
import json

import lightgbm as lgb
import numpy as np

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import digest as ids_digest
from ..dec05_global_panel.train import CONFIG, ROUNDS
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR,SOURCE
from ..fdx_pilot import blend
from .fit import NATIVE_IDS,source
from .offset_pool import exposure
from .trees import OUT,matrix

DEST=OUT/"active-selection"
ARMS=("uniform","low","high")
COUNT=8192


def disagreement(raw,n):
    off=n.cumsum()-n
    group=np.repeat(np.arange(len(n)),n)
    p=[]
    for k in NATIVE_IDS:
        s=raw[k].astype("f8")
        q=np.exp(s-np.maximum.reduceat(s,off)[group])
        p.append(q/np.add.reduceat(q,off)[group])
    center=sum(p)/len(p)
    js=sum(np.add.reduceat(q*np.log(q/center),off) for q in p)/len(p)
    if not np.isfinite(js).all() or js.min() < -1e-10:
        raise ValueError("Invalid disagreement")
    return js


def make_panel(table,role,n,prob,js):
    rng=np.random.default_rng(128613)
    u,f,h,ts=(table[k].to_numpy() for k in ("user_id","feed_id","H","timestamp"))
    # Select one source slate per known buyer across all arms and the calibration set.
    eligible=rng.permutation(np.flatnonzero(role==0))
    key=np.where(u[eligible]>0,u[eligible],-1-f[eligible].astype("i8"))
    _,j=np.unique(key,return_index=True)
    eligible=rng.permutation(eligible[j])
    cal=eligible[:4096]
    active=eligible[4096:]
    day=(ts-ts.min())//86400
    cell=(((day.astype("i8")*512+n)*4+np.digitize(h,[1,32,128]))*5+np.digitize(prob,[.10,.25,.50,.80]))
    active=active[np.argsort(cell[active],kind="stable")]
    _,starts,counts=np.unique(cell[active],return_index=True,return_counts=True)
    parts={a:[] for a in ARMS}
    for lo,count in zip(starts,counts,strict=True):
        m=count//3
        if not m:continue
        chunk=active[lo:lo+count]
        parts["uniform"].append(chunk[:m])
        # The random third was sampled before the remaining slates were sorted by disagreement.
        ranked=chunk[m:][np.argsort(js[chunk[m:]],kind="stable")]
        parts["low"].append(ranked[:m])
        parts["high"].append(ranked[-m:])
    arrays={k:np.concatenate(v) for k,v in parts.items()}
    available=len(arrays["uniform"])
    take=rng.choice(available,COUNT,replace=False)
    arms={k:ix[take] for k,ix in arrays.items()}
    for k,ids in arms.items():
        np.testing.assert_array_equal(cell[ids],cell[arms["uniform"]])
    selected=np.r_[cal, *(arms[a] for a in ARMS)]
    if np.unique(selected).size!=len(selected) or np.any(role[selected]!=0):
        raise ValueError("Reused or non-early observations")
    rec={"seed":128613,"available_triplets":available,"slates_per_arm":COUNT,"rows":int(n[arms["uniform"]].sum()),
         "calibration":len(cal),"calibration_sha":ids_digest(f[cal]),"match":["candidate count","day","history bins 1/32/128","exploration bins .10/.25/.50/.80"],
         "arms":{a:{"sha":ids_digest(f[ids]),"mean_js":float(js[ids].mean()),"mean_p":float(prob[ids].mean())} for a,ids in arms.items()}}
    return {a:np.sort(ids) for a,ids in arms.items()},cal,rec


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    tab,raw,y,role,prob,original=source()
    n=tab["M"].to_numpy().astype("i8")
    arms,cal,rec=make_panel(tab,role,n,prob,disagreement(raw,n))
    (DEST/"panel.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Selected",rec,flush=True)
    x,n,native,names,rows=matrix("train",tab,raw)
    del raw
    g=np.repeat(np.arange(len(n)),n)
    calrole=np.full(len(n),-1)
    calrole[cal]=0
    offset=exposure(tab,calrole,prob,n,n.cumsum()-n,g)
    later=role==1
    trees={}
    rep={"selection":rec,"source":original["split"],"source_held":{},"transfer_share":.125}
    for arm,idx in arms.items():
        use=np.isin(np.arange(len(n)),idx)[g]
        path=DEST/f"{arm}.lgb"
        if path.exists():
            m=lgb.Booster(model_file=str(path))
        else:
            d=lgb.Dataset(x[use],label=y[use],group=n[idx],feature_name=names,init_score=(native+offset)[use])
            m=lgb.train(CONFIG,d,num_boost_round=ROUNDS)
            pending=path.with_suffix(".pending")
            m.save_model(pending)
            pending.replace(path)
        if m.current_iteration()!=ROUNDS or m.feature_name()!=names:raise ValueError("Wrong fitted ranker")
        trees[arm]=m
        pred=native[later[g]]+m.predict(x[later[g]],num_threads=2).astype("f4")
        rep["source_held"][arm]=float(score(n[later],y[later[g]],pred).mean())
        print(arm,rep["source_held"][arm],flush=True)
    del x
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    parent=lgb.Booster(model_file=str(OUT/"residual.lgb"))
    ref=json.loads((OUT/"verified/receipt.json").read_text())
    if ref["model_sha"]!=digest(OUT/"residual.lgb"):raise ValueError("Changing base")
    for split,tab in (("val",v),("test",t)):
        x,n,native,fields,rows=matrix(split,tab,teacher_members(split))
        if fields!=names:raise ValueError("Changed features")
        values={a:native+m.predict(x,num_threads=2).astype("f4") for a,m in trees.items()}
        delta=zscore(native+parent.predict(x,num_threads=2).astype("f4"),n)-zscore(native,n)
        del x
        stud=zscore(zscore(np.load(SOURCE/f"early-{split}.npy"),n),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)+.125*stud+.125*delta
            final=inc+.125*(zscore(values["high"],n)-zscore(values["uniform"],n))
            if mode=="test":
                rep["submission"]=blend.serialize_submission(DEST/"submission.parquet",final,kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            all_scores={**values,"fixed":final,"anchor":inc}
            per={k:score(n,y,s)[mask] for k,s in all_scores.items()}
            met={}
            for k,s in all_scores.items():
                obs,sig=scores.official_report(labels,s,v,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],per[k].mean(),rtol=0,atol=2e-10)
                met[k]=obs["held"]
            np.testing.assert_allclose(met["anchor"],ref[mode]["ndcg"],rtol=0,atol=2e-10)
            for a,b in (("high","uniform"),("high","low"),("fixed","anchor")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rep[mode],rep["organizer"]=met,sig
    (DEST/"results.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"],rep["temporal"],flush=True)


if __name__=="__main__":
    main()
