"""CPU-only descriptive SID-branch utilization audit. No target is used to fit anything."""
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PILOT = ROOT / "experiments/sid_pilot_20261118"
sys.path[:0] = [str(PILOT), str(ROOT)]
from sid_data import codes_for, load_assets
from research.semantic_ids_20261118.quantize import load_vectors
from neural_train import FIT_END,TUNE_END

KEYS = ("category.first_sid.weight", "category.full_sid.weight")
VAL = Path("/tmp/avito-model-plan/real_val")
SCRATCH = Path("/tmp/avito-fulltrain/sid-results/sid-pilot/runs")


def state(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v.numpy() for k,v in ck["state_dict"].items()}


def q(values):
    return dict(zip(("p10","median","p90"),np.quantile(values,[.1,.5,.9]).tolist()))


def coverage(W):
    n = np.linalg.norm(W[1:],axis=1)
    return {"active":int((n>0).sum()),"rows":len(n),"active_l2":q(n[n>0]),
            "padding_l2":float(np.linalg.norm(W[0]))}


def backbone_shift(model, reference):
    groups = {"backbone":list(reference)}
    for prefix in ("item","user","numeric","encoder","head"):
        groups[prefix] = [k for k in reference if k.startswith(prefix+".")]
    def drift(keys):
        den=sum(np.square(reference[k].astype(float)).sum() for k in keys)
        num=sum(np.square(model[k].astype(float)-reference[k].astype(float)).sum() for k in keys)
        return float(np.sqrt(num/den))
    return {k:drift(v) for k,v in groups.items()}


def exposure_counts(codes, target, cdf, cat, mask,model):
    c=codes[mask].astype(np.int32)
    t=target[mask]
    category = cat[mask].astype(np.int32)
    category[cdf[category,-1]==0]=len(cdf)-1
    eligible=(c>=0).all(axis=1)
    c=c[eligible]
    pair=c[:,0]*64+c[:,1]
    count=np.bincount(pair,minlength=4096)
    p=count[count>0]/len(pair)
    order=np.sort(count)[::-1].cumsum()
    nz_row=np.linalg.norm(model[KEYS[1]][1:],axis=1)>0
    supported=nz_row[pair]
    support_table=np.diff(cdf.astype(np.int64),prepend=0,axis=1)>0
    return {"all_candidate_slots":int(mask.sum()), "eligible":int(eligible.sum()),
        "eligible_positives":int(t[eligible].sum()),
        "observed_distinct_c1":len(np.unique(c[:,0])), "observed_distinct_pairs":len(p),
        "shannon_effective_pairs":float(np.exp(-(p*np.log(p)).sum())),
        "pairs_for_90pct_slots":int(np.searchsorted(order,.90*len(pair))+1),
        "eligible_slots_with_nonzero_fine_row_fraction":float(supported.mean()),
        "eligible_positives_with_nonzero_fine_row_fraction":float(supported[t[eligible]>0].mean()),
        "eligible_slots_with_pair_outside_matched_category_cdf_fraction":
            float((~support_table[category[eligible],pair]).mean())}


def magnitudes(model, x, cat, codes):
    ok=(codes>=0).all(axis=1)
    c=codes[ok].astype(np.int32)
    first=model[KEYS[0]][c[:,0]+1]
    fine=model[KEYS[1]][c[:,0]*64+c[:,1]+1]
    cat_vec=model["category.weight"][cat[ok]]
    vectors=x[ok].astype(np.float32)
    direction=vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)*np.sqrt(128.)
    item=direction@model["item.weight"].T + model["item.bias"]
    sizes={k:np.linalg.norm(v,axis=1) for k,v in (("coarse",first),("fine",fine),
        ("sid_sum",first+fine),("category",cat_vec),("item_projection",item),("item_plus_category",item+cat_vec))}
    return {"eligible_slots":int(ok.sum()),"l2":{k:q(v) for k,v in sizes.items()},
            "sid_l2_over_item_plus_category_l2":q(sizes["sid_sum"]/sizes["item_plus_category"])}


def main():
    torch.set_num_threads(1)
    assets=load_assets(PILOT/"sid_assets.npz")
    vectors=load_vectors(VAL)
    files=sorted((VAL/"impressions").glob("*.parquet"))
    fields=["item_id","item_id__embedding_idx","category_id","target"]
    raw=(pl.scan_parquet(files).filter(pl.col("timestamp")>FIT_END)
         .select("feed_id","timestamp",*fields).explode(*fields).sort("feed_id","item_id")
         .collect())
    ts=raw["timestamp"].to_numpy()
    ids=raw["item_id"].to_numpy()
    ix=raw["item_id__embedding_idx"].to_numpy()
    cat=raw["category_id"].to_numpy()
    lab=raw["target"].to_numpy()
    sel=np.arange(0,len(ix),19)
    sample=np.zeros((len(sel),128),dtype=np.int8)
    valid=ix[sel]>=0
    sample[valid]=vectors[ix[sel][valid]]
    pretrained=state(ROOT/"solution/history-neural-fulltrain-r02/seed-666/pretrained.pt")
    report={"readout":"nonzero row denotes a parameter row updated from zero; magnitude excludes numeric feature projection and does not establish impact on NDCG",
            "magnitude_sample":"Every nineteenth chronological-evaluation candidate after sorting by feed and item, only eligible vectors",
            "arms":{}}
    for arm in ("semantic","random"):
        model=state(ROOT/"solution/sid-prefix-pilot-20261118/checkpoints"/arm/"model.pt")
        warm=state(SCRATCH/arm/"warm.pt")
        codes=np.full((len(ix),2),-1,dtype=np.int16)
        for start in range(0,len(ix),32768):
            end=min(start+32768,len(ix))
            local=np.flatnonzero(ix[start:end]>=0)+start
            codes[local]=codes_for(vectors[ix[local]],ids[local],cat[local],arm,assets)
        report["arms"][arm]={
            "production":{k:coverage(warm[k]) for k in KEYS},
            "final":{k:coverage(model[k]) for k in KEYS},
            "table_randomized_relative_change":{k:float(np.linalg.norm(model[k]-warm[k])/np.linalg.norm(warm[k])) for k in KEYS},
            "relative_Frobenius_from_initial":backbone_shift(model,pretrained),
            "magnitude":magnitudes(model,sample,cat[sel],codes[sel]),
            "split":{name:exposure_counts(codes,lab,assets.cdf,cat,mask,model)
                     for name,mask in (("tune",ts<=TUNE_END),("late",ts>TUNE_END))}}
    (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({a:{k:v[k] for k in ("magnitude","split")} for a,v in report["arms"].items()}))


if __name__=="__main__":
    main()
