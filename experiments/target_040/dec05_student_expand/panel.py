"""Pair previously used and unused bounded training slates without inspecting their clicks."""
import hashlib
import json

import numpy as np
from avito_ranker.data.flatten import read_feeds

from ..dec04_native.panel import OUT as NATIVE

OUT=NATIVE.parent/"dec05_student_expand"
COUNT=16384
SEED=1205983


def digest(array):
    return hashlib.sha256(np.asarray(array,dtype="<i8").tobytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train=read_feeds("train")
    users, sizes, ts = (train[k].to_numpy() for k in ("user_id","M","timestamp"))
    used=np.load(NATIVE/"distilled/source-fidx.npy")
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        roster,prob=p["roster"],p["prob"]
    if len(used)!=427302 or len(roster)!=630241 or not np.isin(used, roster).all():
        raise ValueError("Wrong bounded student roster")
    rng=np.random.default_rng(SEED)
    eligible_users=np.concatenate([read_feeds(s)["user_id"].to_numpy() for s in ("val","test")])
    ok=~np.isin(users[roster],eligible_users[eligible_users>0])
    parent_users=users[used]
    parent=np.isin(roster,used)
    new=ok & ~parent & ~np.isin(users[roster],parent_users[parent_users>0])
    old=ok & parent
    halfday=(ts[roster]-ts[roster].min())//43200
    strata=(halfday.astype("i8")*512+sizes[roster])*21+np.floor(np.clip(prob,0,1)*20).astype("i8")
    pairs=[]
    for mask in (old,new):
        order=rng.permutation(np.flatnonzero(mask))
        order=order[np.argsort(strata[order],kind="stable")]
        code,left,count=np.unique(strata[order],return_index=True,return_counts=True)
        pairs.append({k:order[a:a+n] for k,a,n in zip(code,left,count,strict=True)})
    seen,unused=[],[]
    for key in sorted(pairs[0].keys() & pairs[1].keys()):
        m=min(len(pairs[0][key]),len(pairs[1][key]))
        seen.append(pairs[0][key][:m])
        unused.append(pairs[1][key][:m])
    a,b=np.concatenate(seen),np.concatenate(unused)
    pick=rng.choice(len(a),COUNT,replace=False)
    a,b=a[pick],b[pick]
    np.testing.assert_array_equal(strata[a],strata[b])
    ua,ub=users[roster[a]],users[roster[b]]
    if np.isin(ub[ub>0],parent_users).any() or np.isin(ua[ua>0],ub).any():
        raise ValueError("A new known buyer was in parent training")
    calibration=old & ~np.isin(roster,roster[a]) & ~np.isin(users[roster],ua[ua>0])
    cal=np.sort(rng.choice(np.flatnonzero(calibration),16384,replace=False))
    np.savez(OUT/"paired.npz",old=roster[a],new=roster[b],calibration=roster[cal])
    out={"raw_train":len(train),"source_roster":len(roster),"student_fit":len(used),"source_sha":digest(roster),
         "initial_fit_sha":digest(used),"eligible_new":int(new.sum()),"eligible_old":int(old.sum()),
         "matchable_pairs":sum(len(x) for x in seen),"pairs":COUNT,"rows_per_arm":int(sizes[roster[a]].sum()),
         "mean_exploration":{"old":float(prob[a].mean()),"new":float(prob[b].mean())},
         "paired_by":["exact candidate count","12-hour interval","exploration probability in bins of width .05"],
         "sha":{"old":digest(roster[a]),"new":digest(roster[b]),"calibration":digest(roster[cal])}}
    (OUT/"panel.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out,flush=True)


if __name__=="__main__":
    main()
