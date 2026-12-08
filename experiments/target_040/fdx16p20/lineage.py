"""Recover the original 25 teacher definitions, including the lab's recurrent and cooldown members."""
import hashlib
import json
from pathlib import Path
import tomllib

from .configure import UPSTREAM


def published(member,where):
    path = UPSTREAM/"lab"/where/"logs"/(member+".json")
    data = json.loads(path.read_text())
    if data["args"]["variant"]!=member:
        raise ValueError(f"Log identity differs for {member}")
    return data,dict(path=str(path.relative_to(UPSTREAM)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def catalog():
    recipes = UPSTREAM/"configs/recipes"
    pools = {n:tomllib.loads((recipes/f"teacher_mean{n}.toml").read_text())["dumps"] for n in (11,25)}
    names = {n:[k for d in groups for k in d["members"]] for n,groups in pools.items()}
    if names[25][:11]!=names[11] or len(set(names[25]))!=25:
        raise ValueError("Unexpected teacher membership")
    teachers,initializers = {},{}
    for name in names[25]:
        if name.startswith("r6_cd_m02_"):
            d,info = published(name,"nn_x/r6")
            seed = int(name.split("_r")[-1])
            base = f"v17_pre2s_s{seed}"
            args,source = published(base,"nn")
            if (d["args"]["init"]!=f"<repo>/nn/ckpt/{base}@77500.pt" or args["args"]["seed"]!=seed
                    or "77500" not in args["args"]["save_steps"].split(",")):
                raise ValueError(f"Unverified pre-cooldown snapshot for {name}")
            score = next(r["val_ndcg"] for r in args["history"] if r["step"]==77500)
            initializers[base] = dict(**source,trainer="lab/nn/train.py",seed=seed,required_step=77500,author_snapshot_val=score)
            info.update(initializer=base,initializer_step=77500,trainer="lab/nn_x/r6/train.py")
        elif name.startswith("v23_gru_"):
            d,info = published(name,"nn")
            if d["args"]["arch"]!="gru" or d["args"]["epochs"]!=10:
                raise ValueError(f"Invalid GRU lineage for {name}")
            info.update(trainer="lab/nn/train.py",launcher="lab/nn/run_final10.sh")
        else:
            light = name.startswith("abl_")
            d,info = published(name,"nn_x/abl" if light else "nn_x/w5")
            info.update(trainer="scripts/04_train_member.py",
                        recipe="teacher_hard_label_popularity_light.toml" if light else "teacher_hard_label.toml")
        teachers[name] = dict(**info,seed=d["args"]["seed"],epochs=d["args"]["epochs"],author_val=d["val_ndcg"])
    ensemble = tomllib.loads((UPSTREAM/"configs/ensembles/fdx16p20_ps.toml").read_text())
    students = {}
    for kind,members in ensemble["members"].items():
        for name in members:
            d,info = published(name,"nn_x/w5" if kind=="full_view" else "nn_x/abl")
            a = d["args"]
            if a["epochs"]!=10 or not a["holdout_in_train"]:
                raise ValueError(f"Incomplete student training for {name}")
            if kind=="full_view" and (a["pseudo_ratio"],a["pseudo_w"],a["pseudo_head"],a["pseudo_gap_min"],
                                     a["pseudo_gap_max"],a["pseudo_tmax"])!=(1.,.3,1,16,64,63):
                raise ValueError("The pseudo-slate settings differ")
            students[name] = dict(**info,kind=kind,seed=a["seed"],teacher="mean25" if "t25" in name else "mean11",
                                  epochs=a["epochs"],author_val=d["val_ndcg"],author_kept_step=d.get("kept_step",d.get("best_step")))
    return dict(pools=names,plateau_initializers=initializers,teachers=teachers,students=students)


if __name__=="__main__":
    record=catalog()
    Path(__file__).with_name("teacher-student-lineage.json").write_text(json.dumps(record,indent=2)+"\n")
    print({k:len(v) for k,v in record.items()},flush=True)
