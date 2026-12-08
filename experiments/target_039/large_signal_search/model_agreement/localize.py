"""Exploratory localization using only the original separate rank and size partitions."""
import json
import numpy as np
import polars as pl
from .library import WORK,DATA,HERE
from .measure import GROUPS,PERIODS

def main():
    p=pl.read_parquet(WORK/"val-pairs.parquet");d=np.load(DATA)
    off=d["off"];n=np.diff(off);a=p["upper_row"].to_numpy();v=p["lower_row"].to_numpy()
    g=np.searchsorted(off[1:],a,side="right")
    y=d["y"].astype("i4");D=1/np.log2(np.arange(n.max())+2.)
    ideal=np.r_[0,D.cumsum()][np.add.reduceat(y,off[:-1])]
    gain=(y[v]-y[a])*(D[p["r1"].to_numpy()-1]-D[p["r2"].to_numpy()-1])/ideal[g]
    rank=p["rank_bin"].to_numpy();sz=p["size_bin"].to_numpy()
    cuts=json.loads((HERE/"results.json").read_text())["margin_cuts"]
    keys=np.column_stack([p[k].to_numpy() for k in ("cat","size_bin","rank_bin","gap_bin")]+[np.digitize(p["margin"],cuts)])
    cells={**{s:rank==j for j,s in enumerate(("rank1_2","rank3_5","rank6_10","rank11_20","rank21_50","rank51_119","rank120plus"))},
           **{s:sz==j for j,s in enumerate(("short","mid","long"))}}
    results={}
    for w in PERIODS:
        fm=d[w];m=fm[g];nf=int(fm.sum());cost=gain[m]
        strata=[]
        for k in (keys,np.column_stack((keys,n[g]))):
            _,index=np.unique(k[m],axis=0,return_inverse=True);strata.append((index,np.bincount(index)))
        out={}
        for tag,actors in GROUPS.items():
            vote=np.ones(int(m.sum()),bool)
            for actor in actors:vote&=p[actor].to_numpy()[m]==1
            weights=[]
            for index,counts in strata:
                selected=np.bincount(index,weights=vote,minlength=len(counts));weights.append(selected[index]/counts[index])
            for cname,eligible in cells.items():
                within=eligible[m]
                sel=within&vote
                real=cost[sel].sum()/nf
                out[tag+"/"+cname]={"pairs":int(sel.sum()),"fixed":int((cost[sel]>0).sum()),"spoiled":int((cost[sel]<0).sum()),
                    "delta":float(real),"ceiling":float(np.maximum(cost[sel],0).sum()/nf),
                    "excess_binned":float(real-(weights[0][within]*cost[within]).sum()/nf),
                    "excess_exact":float(real-(weights[1][within]*cost[within]).sum()/nf)}
        results[w]=out
    considered={};elig=[]
    cols=("delta","excess_binned","excess_exact")
    for name in results["fit"]:
        cell=[results[w][name] for w in ("fit","cal")]
        if any(row["fixed"]+row["spoiled"]<nt for row,nt in zip(cell,[40,25])):continue
        elig.append(name)
        criterion=min(r[c] for c in cols for r in cell)
        if criterion>0:considered[name]=criterion
    winner=max(considered,key=considered.get) if considered else None
    agreed={name:{w:results[w][name] for w in PERIODS} for name in considered if all(
        results[w][name]["fixed"]+results[w][name]["spoiled"]>=25 and min(results[w][name][c] for c in cols)>0
        for w in ("early","late"))}
    report={"opted_axes":"Six pre-existing blocks by seven disjoint rank bins or three disjoint length bins; no rank × length intersections",
            "total":len(results["fit"]),"enough_decisive_early":len(elig),"fit_cal_eligible":considered,
            "chosen_by_fit_cal":winner,"posthoc_pass_all_four":agreed,"waves":results}
    (HERE/"localization.json").write_text(json.dumps(report,indent=2)+"\n")
    print(len(elig),considered,winner)
    if winner:print({w:results[w][winner] for w in PERIODS})
    print("all repeated",list(agreed))
if __name__=="__main__":main()
