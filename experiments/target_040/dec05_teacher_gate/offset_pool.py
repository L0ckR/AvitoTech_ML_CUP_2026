"""Fit the relative evidence from four independent rankers with a cross-buyer exposure offset."""
import json

import numpy as np
from scipy.optimize import minimize

from ..dec04_native.train import DIST_EDGES, POS_EDGES, SIZE_EDGES, nuisance
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .fit import DEST, E125_IDS, NATIVE_IDS, inputs, source, weights

OUT = DEST / "offset-pool"
ANCHOR = DEST.parent / "dec05_pair_pool/trajectory-equal"
RIDGE = .15


def representation(p, n, off, g, w):
    native = p[:, NATIVE_IDS].astype("f8")
    base = np.log((native @ (w[NATIVE_IDS]/w[NATIVE_IDS].sum())).clip(1e-30))
    logn = np.log(n)[g]
    member = np.log(native.clip(1e-30))
    # Corrections vanish where all four teachers agree. The second group lets
    # the fit distinguish disagreements about the top from those in the tail.
    x = np.column_stack((member-base[:,None], np.maximum(member+logn[:,None]-1,0)-
                         np.maximum(base+logn-1,0)[:,None])).clip(-5,5)
    external = p[:, E125_IDS] @ w[E125_IDS]
    return base, np.ascontiguousarray(x), external


def exposure(meta, role, prob, n, off, g):
    ids = np.arange(len(n))
    np.testing.assert_array_equal(n, meta["M"].to_numpy())
    logs, folds = nuisance(meta, {"roster":ids, "prob":prob}, np.flatnonzero(role==0))
    origin = np.load(blend.FLAT/"train/cand_pos.npy", mmap_mode="r")
    slot = origin[meta["cand_off"].to_numpy()[g] + np.arange(len(g))-off[g]].astype("i4")
    end = np.maximum.reduceat(slot, off)[g]
    length = np.digitize(n,SIZE_EDGES,right=True)[g]
    pos = np.digitize(slot,POS_EDGES,right=True)
    dist = np.digitize(end-slot,DIST_EDGES,right=True)
    cell = ((length*(len(POS_EDGES)+1)+pos)*(len(DIST_EDGES)+1)+dist)*2+(end>=30)
    return .85*logs[folds[g],cell]


def fit(base, x, y, n, offset, prob):
    off = n.cumsum()-n
    g = np.repeat(np.arange(len(n)),n)
    clicks = np.add.reduceat(y,off)
    group = np.digitize(prob,[.25,.80])
    class_n = np.bincount(group[clicks>0],minlength=3)
    mass = (clicks>0)/(3*class_n[group])
    target = y/np.maximum(clicks[g],1)
    yw = target*mass[g]
    target_x = yw@x
    initial = base+offset
    def loss(w):
        v = initial + x@w
        top = np.maximum.reduceat(v,off)
        p = np.exp(v-top[g])
        den = np.add.reduceat(p,off)
        ll = mass@(top+np.log(den))-yw@v
        grad = (p*(mass/den)[g])@x-target_x
        return ll+.5*RIDGE*(w@w), grad+RIDGE*w
    solution = minimize(loss,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,
                        options={"gtol":1e-7,"ftol":1e-11,"maxiter":40})
    if not solution.success:
        raise ValueError(solution.message)
    return solution.x


def pool(base, x, external, n, off, g, native_mass, coef):
    v = base+x@coef
    p = np.exp(v-np.maximum.reduceat(v,off)[g])
    p /= np.add.reduceat(p,off)[g]
    return np.log((external+native_mass*p).clip(1e-30)).astype("f4")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    gate = json.loads((DEST/"results.json").read_text())
    w = weights(np.ones((1,1)),np.array(gate["coefs"]["constant"]))[0]
    native_mass = w[NATIVE_IDS].sum()
    meta, raw, y, role, prob, canonical = source()
    temp = gate["temperature"]
    p, _, n, off, g = inputs(meta,raw,temp)
    del raw
    base,x,ext = representation(p,n,off,g,w)
    exp = exposure(meta,role,prob,n,off,g)
    rows = role[g]==0
    selected_n = n[role==0]
    earlier = exp[rows]
    start = selected_n.cumsum()-selected_n
    rng = np.random.default_rng(81531)
    shuffled = earlier.copy()
    for i,k in zip(start, selected_n, strict=True):
        rng.shuffle(shuffled[i:i+k])
    coefs = {"constant":np.zeros(x.shape[1])}
    for tag,offset in (("plain",0.),("shuffled",shuffled),("position",earlier)):
        coefs[tag] = fit(base[rows],x[rows],y[rows],selected_n,offset,prob[role==0])
        print("Fitted",tag,coefs[tag],flush=True)
    result = {"source_split":canonical["split"],"native_coefficients":{k:v.tolist() for k,v in coefs.items()},
              "temperature":temp,"penalty":RIDGE,"source_control":{},"w":w.tolist()}
    for tag,c in coefs.items():
        s = pool(base,x,ext,n,off,g,native_mass,c)
        result["source_control"][tag] = float(score(n,y,s)[role==1].mean())
    del p,x,ext,base,exp,earlier,shuffled
    val, vg, labels, test, keys, masks, _ = split_data()
    uid, fid = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    for split, table in (("val",val),("test",test)):
        p,_,n,off,g = inputs(table,teacher_members(split),temp)
        base,x,ext = representation(p,n,off,g,w)
        pool_scores = {tag:zscore(pool(base,x,ext,n,off,g,native_mass,c),n) for tag,c in coefs.items()}
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc = zscore(np.load(ANCHOR/f"{mode}.npy"),n)
            final = inc + .25*(pool_scores["position"]-pool_scores["constant"])
            write_array(OUT/f"{mode}.npy",final)
            if split=="test":
                result["submission"] = blend.serialize_submission(OUT/"submission.parquet",final,keys,blend.TEMPLATE)
                result["test_vs_anchor"] = blend.test_changes(final,inc,g,n,keys[:,1])
                continue
            mask = masks["all" if mode=="oof" else "late"]
            values = {**pool_scores,"anchor":inc,"residual":final}
            per = {k:score(n,labels["target"].to_numpy(),v)[mask] for k,v in values.items()}
            stats = {}
            for name,v in values.items():
                obs,sig = scores.official_report(labels,v,val,vg,{"held":mask})
                np.testing.assert_allclose(obs["held"],per[name].mean(),atol=2e-10,rtol=0)
                stats[name] = obs["held"]
            np.testing.assert_allclose(stats["constant"],gate["official"][mode]["constant"],atol=2e-6,rtol=0)
            for ref in ("constant","plain","shuffled"):
                stats[f"position_minus_{ref}"] = blend.pair(per["position"],per[ref],uid[mask],fid[mask])
            stats["residual_minus_anchor"] = blend.pair(per["residual"],per["anchor"],uid[mask],fid[mask])
            result[mode] = stats
            result["organizer"] = sig
            print(mode,stats,flush=True)
    (OUT/"results.json").write_text(json.dumps(result,indent=2, allow_nan=False)+"\n")


if __name__=="__main__":
    main()
