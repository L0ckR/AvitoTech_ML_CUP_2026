"""Test a new independent group of four feature seeds without changing any source example."""
import gc
import json

import lightgbm as lgb
import numpy as np

from ..dec04_readout.ridge import digest,score,zscore
from ..dec04_stack import scores
from ..dec05_archived_adapters.replay import OUT as ARCHIVE
from ..dec05_global_panel.train import CONFIG,ROUNDS
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_stale_category.infer import OUT as STALE
from ..dec05_student_views.evaluate import OUT as VIEWS
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .bag_buyers import DEST,SEEDS
from .fit import source
from .offset_pool import exposure
from .trees import matrix,OUT

AREA=DEST/"replication"
NEW=(31627,46591,58403,69709)


def train():
    if all((AREA/f"seed-{seed}.lgb").exists() for seed in NEW):return
    table,raw,y,role,prob,canonical=source()
    x,n,native,names,rows=matrix("train",table,raw)
    if (role==0).sum()!=42429:raise ValueError("Unexpected source buyers")
    group=np.repeat(np.arange(len(n)),n)
    slot=exposure(table,role,prob,n,n.cumsum()-n,group)
    use=(role==0)[group]
    inputs=x[use]
    target=y[use]
    offset=(native+slot)[use]
    sizes=n[role==0]
    del x
    for seed in NEW:
        path=AREA/f"seed-{seed}.lgb"
        if path.is_file():continue
        ds=lgb.Dataset(inputs,label=target,group=sizes,init_score=offset,feature_name=names)
        model=lgb.train({**CONFIG,"seed":seed},ds,num_boost_round=ROUNDS)
        tmp=path.with_suffix(".pending")
        model.save_model(tmp);tmp.replace(path)
        print("fit",seed,flush=True)


def evaluate():
    src=json.loads((DEST/"all-seeds/results.json").read_text())
    arch=VIEWS/"stochastic-archive"
    archive_receipt=json.loads((arch/"verified/results.json").read_text())
    paths=[OUT/"residual.lgb",*[DEST/f"all-{j}.lgb" for j in range(1,len(SEEDS))],*[AREA/f"seed-{k}.lgb" for k in NEW]]
    for path in paths[:4]:
        if digest(path)!=src["hashes"][path.name]:raise ValueError("First four models differ")
    models=[lgb.Booster(model_file=str(path)) for path in paths]
    rep={"old_seeds":SEEDS,"new_seeds":NEW,"sha":{f.name:digest(f) for f in paths},"share":.125,
         "scope":"common-panel tree comparison, plus a separate transfer into the historical full-train archive",
         "rule":"repeat the first four with four new feature seeds, then combine all eight equally","bounded":{},"archive":{}}
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    for split,tab in (("val",v),("test",t)):
        x,n,native,fields,rows=matrix(split,tab,teacher_members(split))
        if any(m.feature_name()!=fields or m.current_iteration()!=ROUNDS for m in models):raise ValueError("Wrong deployment trees")
        p=np.stack([m.predict(x,num_threads=2).astype("f4") for m in models])
        del x
        solo=native+p[0]
        zbase=zscore(solo,n)
        pools={"four":p[:4].mean(0),"new_four":p[4:].mean(0),"eight":p.mean(0)}
        delta={k:.125*(zscore(native+s,n)-zbase) for k,s in pools.items()}
        stochastic=zscore(np.load(arch/f"log_mean_probability-{split}.npy"),n)-zscore(np.load(arch/f"deterministic-{split}.npy"),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            base=np.load(STALE/f"stochastic-skip-{mode}.npy")
            full=zscore(np.load(ARCHIVE/f"{mode}.npy"),n)+.125*stochastic
            for name,inc in (("bounded",base),("archive",full)):
                vals={"parent":inc,**{k:inc+d for k,d in delta.items()}}
                if mode=="test":
                    if name=="bounded":
                        np.testing.assert_array_equal(vals["four"],np.load(DEST/"all-seeds/test.npy"))
                    rep[name]["submission"]=blend.serialize_submission(AREA/f"{name}-eight.parquet",vals["eight"],kt,blend.TEMPLATE)
                    write_array(AREA/f"{name}-{mode}.npy",vals["eight"])
                    continue
                mask=masks["all" if mode=="oof" else "late"]
                per={k:score(n,y,b)[mask] for k,b in vals.items()}
                met={}
                for k,b in vals.items():
                    org,sig=scores.official_report(labels,b,v,g,{"held":mask})
                    np.testing.assert_allclose(per[k].mean(),org["held"],rtol=0.,atol=2e-10)
                    met[k]=org["held"]
                if name=="bounded":
                    np.testing.assert_allclose([met["parent"],met["four"]],[src[mode]["parent"],src[mode]["ndcg"]],atol=2e-10,rtol=0.)
                else:np.testing.assert_allclose(met["parent"],archive_receipt[mode]["fixed"],rtol=0.,atol=2e-10)
                for a,b in (("four","parent"),("new_four","parent"),("eight","four"),("eight","parent")):
                    met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
                write_array(AREA/f"{name}-{mode}.npy",vals["eight"])
                rep[name][mode]=met
                rep["organizer"]=sig
    (AREA/"results.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    for name in ("bounded","archive"):print(name,rep[name]["oof"]["eight"],rep[name]["temporal"]["eight"],flush=True)


if __name__=="__main__":
    AREA.mkdir(exist_ok=True,parents=True)
    train()
    gc.collect()
    evaluate()
