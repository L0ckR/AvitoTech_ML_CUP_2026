"""Real choices between products in the same observed f2 group and category."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ...choice_expert.data import RAW,WORK as CHOICE
from ...market.graph import RAW_TRAIN,ROSTER,embeddings


HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-choice-substitutes")
FIELDS=["item_id","category_id","item_id__embedding_idx","pos","target",*RAW]


def main():
    WORK.mkdir(exist_ok=True)
    rng=np.random.default_rng(5191)
    paths=sorted(json.loads(ROSTER.read_text()).values())
    with np.load(CHOICE/"train.npz") as d:
        master=d["feed"]; anchors=d["slot"][:,0]; original_idx=d["cand_idx"][:,0]
    order=np.argsort(master)
    known=master[order]
    vec=embeddings(RAW_TRAIN)
    packs=[]
    for num,path in enumerate(paths):
        df=pl.read_parquet(path,columns=["feed_id",*FIELDS])
        row=np.searchsorted(known,df["feed_id"].to_numpy()).clip(max=len(known)-1)
        has=known[row]==df["feed_id"].to_numpy()
        df=df.filter(has)
        master_rows=order[row[has]]
        n=df["item_id"].list.len().to_numpy().astype(int)
        offs=np.r_[0,n.cumsum()]
        cols={k:df[k].explode().to_numpy() for k in FIELDS}
        numeric=np.column_stack([cols[k] for k in RAW]).astype(np.float16)
        sel=[]; selected_feed=[]; geom=[]
        for j,mi in enumerate(master_rows):
            a,b=offs[j:j+2]; s=slice(a,b)
            pos=cols["pos"][s]; target=cols["target"][s]; cid=cols["item_id"][s]
            chosen=np.flatnonzero((pos==anchors[mi])&(target==1)&(cols["item_id__embedding_idx"][s]==original_idx[mi]))
            if len(chosen)!=1: continue
            p=chosen[0]
            f2=cols["f2"][s]; c=cols["category_id"][s]; emb=cols["item_id__embedding_idx"][s]
            if not .015625<float(f2[p])<.984375 or emb[p]<0: continue
            pool=np.flatnonzero((target==0)&(cid!=cid[p])&(c==c[p])&(emb>=0)&(np.abs(pos-pos[p])<=24))
            if len(pool)<2: continue
            # Exclude repeated occurrences of a listing, retaining the closest displayed slot.
            pool=pool[np.argsort(np.abs(pos[pool]-pos[p]),kind="stable")]
            pool=pool[np.sort(np.unique(cid[pool],return_index=True)[1])]
            same=pool[f2[pool]==f2[p]]
            if not len(same): continue
            # The hard pair shares both structural keys. Among up to eight close exposures
            # select the most similar real unchosen listing in the published item geometry.
            same=same[:8]
            x=vec[emb[same]].astype(np.float32); q=vec[emb[p]].astype(np.float32)
            cos=(x@q)/(np.linalg.norm(x,axis=1)*np.linalg.norm(q)).clip(1e-6)
            h=same[int(cos.argmax())]
            # Length, buyer, chosen item and category agree. Match negative slot distance
            # as closely as possible while sampling uniformly among remaining tied listings.
            alt=pool[pool!=h]
            if not len(alt): continue
            diff=np.abs(np.abs(pos[alt]-pos[p])-abs(pos[h]-pos[p]))
            cn=int(rng.choice(alt[diff<=diff.min()+1]))
            altvec=vec[emb[cn]].astype(np.float32)
            simctrl=float((altvec@q)/max(np.linalg.norm(altvec)*np.linalg.norm(q),1e-6))
            selected_feed.append(mi);sel.append([a+p,a+h,a+cn])
            geom.append([float(cos.max()),simctrl, f2[cn]==f2[p]])
        if not sel:continue
        idx=np.asarray(sel)
        packs.append(dict(row=np.asarray(selected_feed),ix=cols["item_id__embedding_idx"][idx],cat=cols["category_id"][idx],
                          slot=cols["pos"][idx],raw=numeric[idx],diagnostic=np.asarray(geom,np.float32)))
        if (num+1)%32==0: print("Prepared",num+1,"shards",sum(len(q["row"]) for q in packs),flush=True)
    out={k:np.concatenate([p[k] for p in packs]) for k in packs[0]}
    np.savez(WORK/"pairs.npz",**out)
    with np.load(CHOICE/"train.npz") as d:
        t=d["timestamp"][out["row"]]
    report={"shards":len(paths),"pairs":len(out["row"]),"fit_before_sept18":int((t<1789689600).sum()),
            "cosine_hard_control":out["diagnostic"][:,:2].mean(0,dtype=float).tolist(),
            "control_same_interior_f2":float(out["diagnostic"][:,2].mean()),
            "mean_absolute_distance_from_clicked_slot":np.abs(out["slot"][:,1:]-out["slot"][:,:1]).mean(0).tolist()}
    (HERE/"sample.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
