"""Measure the value of more recent supervised data on previously unseen source buyers."""
import json

import numpy as np
from avito_ranker.data.flatten import read_feeds

from . import train
from .panel import COUNT, NATIVE, OUT, SEED, digest

DEST = OUT/"recency"
ARMS = ("earlier","recent")


def panel():
    DEST.mkdir(exist_ok=True,parents=True)
    data = read_feeds("train")
    uid, n, h, ts = (data[k].to_numpy() for k in ("user_id","M","H","timestamp"))
    used = np.load(NATIVE/"distilled/source-fidx.npy")
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        roster, prob = p["roster"], p["prob"]
    with np.load(OUT/"paired.npz") as p:
        calibration=p["calibration"]
    parents=json.loads((OUT/"panel.json").read_text())
    if digest(calibration)!=parents["sha"]["calibration"] or digest(roster)!=parents["source_sha"]:
        raise ValueError("Changed source or calibration panel")
    forbidden = np.r_[uid[used], *(read_feeds(s)["user_id"].to_numpy() for s in ("val","test"))]
    eligible = ~np.isin(uid[roster],forbidden[forbidden>0]) & ~np.isin(roster,used)
    dates = ts[roster]
    q1,q2 = np.quantile(dates[eligible], [1/3,2/3])
    windows = (eligible & (dates <= q1), eligible & (dates >= q2))
    ua = uid[roster]
    shared = np.intersect1d(ua[windows[0] & (ua>0)],ua[windows[1] & (ua>0)])
    history = np.digitize(h[roster],[1,8,32,128])
    pbin = np.floor(prob.clip(0,1)*10).astype("i8")
    hour = (dates//21600)%4
    strata = ((n[roster].astype("i8")*5+history)*11+pbin)*4+hour
    pools = []
    rng = np.random.default_rng(SEED+22)
    for mask in windows:
        chosen = rng.permutation(np.flatnonzero(mask & ~np.isin(ua,shared)))
        chosen = chosen[np.argsort(strata[chosen],kind="stable")]
        keys, idx, count = np.unique(strata[chosen],return_index=True,return_counts=True)
        pools.append({k:chosen[i:i+c] for k,i,c in zip(keys,idx,count,strict=True)})
    pairs = [[],[]]
    for k in sorted(pools[0].keys() & pools[1].keys()):
        cap=min(len(pools[0][k]),len(pools[1][k]))
        for side in range(2):
            pairs[side].append(pools[side][k][:cap])
    a,b=(np.concatenate(side) for side in pairs)
    take=rng.choice(len(a),COUNT,replace=False)
    pairs=(a[take],b[take])
    np.testing.assert_array_equal(strata[pairs[0]],strata[pairs[1]])
    if uid[roster[pairs[0]]].dtype.kind not in "iu" or dates[pairs[0]].max()>=dates[pairs[1]].min():
        raise ValueError("Invalid calendar separation")
    selected={k:roster[ix] for k,ix in zip(ARMS,pairs,strict=True)}
    if np.isin(ua[pairs[0]][ua[pairs[0]]>0],ua[pairs[1]]).any():
        raise ValueError("Shared known buyer")
    np.savez(DEST/"paired.npz",**selected,calibration=calibration)
    report = {"source_sha":digest(roster),"source_roster":len(roster),"initial_fit_sha":digest(used),"student_fit":len(used),
              "pairs":COUNT,"rows":int(n[selected["recent"]].sum()),"eligible_new":int(eligible.sum()),"matchable":len(a),
              "matching":["candidate count","history bins 1/8/32/128","exploration bins 0.1","six-hour period in day"],
              "source_mean_exploration":{k:float(prob[ix].mean()) for k,ix in zip(ARMS,pairs,strict=True)},
              "timestamp":{k:[int(ts[ix].min()),float(np.median(ts[ix])),int(ts[ix].max())] for k,ix in selected.items()},
              "sha":{k:digest(x) for k,x in dict(**selected,calibration=calibration).items()}}
    (DEST/"panel.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-only",action="store_true")
    args=parser.parse_args()
    panel()
    if not args.panel_only:
        train.main(DEST,ARMS)
