"""Matched earlier/later events of a single buyer, with frozen train-only frequency bins."""

import ctypes as ct
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path("/tmp/avito-prefix-item-choice")
OUT = ROOT / "within-buyer"
HERE = Path(__file__).resolve().parent
NAMES = ("same_cat_sid", "same_cat_coarse_only", "unrestricted_category")


def read(name):
    return np.load(ROOT / (name + ".npy"), mmap_mode="r")


def balanced(value):
    return float(np.mean((value > 0) + 0.5 * (value == 0)))


def incidence(hist, fit, size):
    counts = np.zeros(size, "i4")
    for start in range(0, len(hist), 8192):
        rows = hist[start:start+8192][fit[start:start+8192]]
        seen = np.sort(rows, axis=1)
        different = np.diff(seen, prepend=np.zeros((len(seen), 1), "i4"), axis=1) != 0
        np.add.at(counts, seen[different], 1)
    return counts


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    library = OUT / "pairs.so"
    subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared",str(HERE/"pairs.cpp"),"-o",str(library)], check=True)
    f = ct.CDLL(str(library)).build_pairs
    def buf(t):
        return np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS")
    f.argtypes = [ct.c_int]*2+[buf(t) for t in ("i4","i1","i1","i1","i2","i4","u1","i4","i1")]
    hist, cat, kind, src = [read("organic-"+k) for k in ("history","cat","type","source")]
    codes, ids, fit = read("train-codes"),read("train-items"),read("organic-fit")
    pop = incidence(hist, fit, len(codes))
    # 0 occurrences has its own cell. Positive counts separated at 1, 2, 4, 8, ...
    cell = np.searchsorted(2**np.arange(26), pop, side="right").astype("u1")
    parts=[]; locations=[]
    for start in range(0, len(hist), 8192):
        loc=slice(start,start+8192)
        n = len(hist[loc])
        dest = np.empty((4*n,6), "i4")
        rival = np.empty((4*n,3), "i1")
        count = f(n, start, hist[loc], cat[loc], kind[loc], src[loc], codes, ids, cell, dest, rival)
        parts.append(dest[:count].copy()); locations.append(rival[:count].copy())
    tasks = np.concatenate(parts); del parts
    spots = np.concatenate(locations); del locations
    fit_tasks = fit[tasks[:,0]]
    results={}
    prior=np.zeros((2,len(codes)),dtype="i4")
    rng=np.random.default_rng(576102)
    for name,select in (("train",fit_tasks),("hold",~fit_tasks)):
        ix=np.flatnonzero(select)
        rng.shuffle(ix)
        data,offsets=tasks[ix],spots[ix]
        # Symmetric scorer requires absolute slots only for the history cutoff; rivals' slots
        # remain in the separate audit array and never enter the handed-off six columns.
        np.save(OUT/f"{name}-tasks.npy",data)
        np.save(OUT/f"{name}-later-slots.npy",offsets)
        print(name, len(data), (data[:,3:]>0).sum(0), flush=True)
        counts=np.bincount(data[:,0],minlength=len(fit))
        info=dict(rows=len(data),users=int((counts>0).sum()),decisions_per_user=np.bincount(counts)[1:].tolist(),arms={})
        assert counts.max()<=4 and np.all(hist[data[:,0],data[:,1]]==data[:,2])
        for j,arm in enumerate(NAMES):
            active=data[:,3+j]>0
            rr=data[active]
            o,p,a,b=rr[:,0],rr[:,1],rr[:,2],rr[:,3+j]
            later=offsets[active,j]
            delta=p-later
            assert np.array_equal(hist[o,later],b) and np.all((delta>0)&(delta<=12))
            assert np.all(ids[a]!=ids[b]) and np.array_equal(cell[a],cell[b])
            assert np.array_equal(kind[o,p],kind[o,later]) and np.array_equal(src[o,p],src[o,later])
            same_cat = cat[o,p]==cat[o,later]
            same_sid = codes[a]==codes[b]
            same_coarse = (codes[a]-1)//64==(codes[b]-1)//64
            if j==0: assert np.all(same_cat & same_sid)
            if j==1: assert np.all(same_cat & same_coarse & ~same_sid)
            if name=="train":
                np.add.at(prior[0],a,1); np.add.at(prior[1],b,1)
            stat=dict(pairs=len(rr),mean_gap=float(delta.mean()),next_adjacent_fraction=float((delta==1).mean()),
                      distance_counts=np.bincount(delta,minlength=13)[1:].tolist(),
                      source_equal_fraction=1.,action_type_equal_fraction=1.,category_equal_fraction=float(same_cat.mean()),
                      exact_sid_equal_fraction=float(same_sid.mean()),coarse_sid_equal_fraction=float(same_coarse.mean()),
                      more_frequent_predicts_earlier=balanced(pop[a]-pop[b]),median_prior_buyer_frequency=[float(np.median(pop[a])),float(np.median(pop[b]))])
            if name=="hold":
                # Posterior from fits only, no user or context. Distinguishes genuine temporal
                # discrimination from simply memorizing items that tend to be observed first.
                fixed=np.log((prior[0]+8.)/(prior[1]+8.))
                stat["learned_item_only_prior_accuracy"]=balanced(fixed[a]-fixed[b])
            info["arms"][arm]=stat
        results[name]=info
    (HERE/"inventory.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    run()
