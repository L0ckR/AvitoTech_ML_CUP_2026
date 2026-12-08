"""Measure orientation support without using a positive label to select any sampled pair."""
import json
import numpy as np
import polars as pl
from .choices import WORK,HERE,ROSTER,RAW_VAL,CUT,POS_EDGES,LEN_EDGES,snapshots


def build():
    paths=sorted(json.loads(ROSTER.read_text()).values())
    chosen,_=snapshots(paths); ids=chosen["feed_id"]
    result=[]; totals=np.zeros(3,dtype="i8")
    for path in paths:
        src=(pl.read_parquet(path,columns=["feed_id","timestamp","user_id","item_id","category_id","pos","target"])
             .filter(pl.col("feed_id").is_in(ids.implode())).with_columns(pl.col("item_id").list.len().alias("size"),pl.col("pos").list.max().alias("maxpos"))
             .explode("item_id","category_id","pos","target").filter((pl.col("item_id")>0)&(pl.col("item_id").hash(seed=283738)%16==0))
             .filter(pl.len().over("feed_id","item_id")==1))
        pair=(src.join(src.select("feed_id","category_id",*[pl.col(x).alias(x+"2") for x in ("item_id","pos","target")]),on=["feed_id","category_id"])
              .filter(pl.col("item_id")<pl.col("item_id2")))
        k=(pair["item_id"].to_numpy().astype("u8")<<np.uint64(32))|pair["item_id2"].to_numpy().astype("u8")
        result.append(pair.select("feed_id","user_id","timestamp","pos","pos2","target","target2","maxpos","size").with_columns(pl.Series("pair",k)))
        totals += [len(src),len(pair),pair["feed_id"].n_unique()]
    pair=pl.concat(result)
    pair.write_parquet(WORK/"unconditional.parquet",compression="zstd")
    return pair


def conditional_user_pairs():
    d=pl.read_parquet(WORK/"reverse_choices.parquet")
    k=d["key"].to_numpy();ts=d["timestamp"].to_numpy(); ori=d["a_before"].to_numpy();y=d["a_won"].to_numpy()
    p=d["top_pos"].to_numpy().astype(float);q=d["bottom_pos"].to_numpy().astype(float);n=d["size"].to_numpy().astype(float)
    terminal=d["maxpos"].to_numpy()-q<4
    st=np.r_[0,1+np.flatnonzero(k[1:]!=k[:-1])];en=np.r_[st[1:],len(k)]
    panels={"train":[],"held":[]}
    raw_counts={}
    for name,global_mask in (("train",ts<CUT),("held",ts>=CUT)):
        eligible=0
        for l,r in zip(st,en):
            ix=np.arange(l,r);valid=global_mask[ix]&~terminal[ix]
            ab=ix[valid&ori[ix]];ba=ix[valid&~ori[ix]]
            if not len(ab) or not len(ba):continue
            av=np.repeat(ab,len(ba));bv=np.tile(ba,len(ab))
            dt=np.abs(ts[av].astype(float)-ts[bv])
            # Calipers permit absolute differences of at most ~2x at each rank and length ratio under 2, within 4 days.
            okay=(dt>0)&(dt<=4*86400)&(np.abs(np.log((p[av]+3)/(p[bv]+3)))<np.log(2)) & (
                np.abs(np.log((q[av]+3)/(q[bv]+3)))<np.log(2)) & (np.abs(np.log(n[av]/n[bv]))<np.log(2))
            acceptable=np.flatnonzero(okay)
            if not len(acceptable):continue
            eligible+=1
            if name=="held" and k[l] in train_keys:continue
            dis=np.abs(np.log((p[av]+3)/(p[bv]+3)))+np.abs(np.log((q[av]+3)/(q[bv]+3)))+.35*np.abs(np.log(n[av]/n[bv]))+.1*dt/(4*86400)
            use=acceptable[np.argmin(dis[acceptable])]
            panels[name].append([av[use],bv[use]])
        raw_counts[name]=eligible
        if name=="train":train_keys=set(k[np.array(panels["train"])[:,0]].tolist())
    rows=[]
    for name,arr in panels.items():
        inds=np.array(arr)
        for z in (0,1):
            rows.append(d[inds[:,z]].with_columns(pl.Series("pair_index",np.arange(len(inds))),pl.lit(z).alias("flip"),pl.lit(name).alias("split")))
    panel=pl.concat(rows).sort("split","pair_index","flip")
    assert panel.group_by("key").len()["len"].max()==2
    assert not set(panel.filter(pl.col("split")=="train")["user_id"])&set(panel.filter(pl.col("split")=="held")["user_id"])
    panel.write_parquet(WORK/"panel.parquet")
    return {n:{"eligible_pairs_in_period":raw_counts[n],"retained_disjoint_pairs":len(x)} for n,x in panels.items()}


def main():
    d=pl.read_parquet(WORK/"unconditional.parquet") if (WORK/"unconditional.parquet").exists() else build()
    summary={}
    # All identities and both orientations are fixed by exposure only, before reading the two target outcomes.
    for name,q in (("all",d),("nonterminal",d.filter(pl.col("maxpos")-pl.max_horizontal("pos","pos2")>=4))):
        q=q.with_columns((pl.col("pos")<pl.col("pos2")).alias("forward"),(pl.col("target")+pl.col("target2")==1).alias("decisive"))
        counts=q.group_by("pair").agg(pl.len().alias("n"),pl.col("forward").sum().alias("f"),pl.col("decisive").sum().alias("dec"),
              (pl.col("forward")&pl.col("decisive")).sum().alias("fd"))
        e=counts.filter((pl.col("f")>0)&(pl.col("f")<pl.col("n")))
        balanced=e.filter((pl.col("f")>=2)&((pl.col("n")-pl.col("f"))>=2)).filter(pl.col("f")/pl.col("n")>=.2).filter(pl.col("f")/pl.col("n")<=.8)
        summary[name]={"exposures":len(q),"listing_pairs":len(counts),"opposite_orientation_pairs":len(e),"opposite_orientation_exposures":int(e["n"].sum()),
              "at_least_one_decisive":int((e["dec"]>0).sum()),"both_orientations_decisive":int(((e["fd"]>0)&(e["fd"]<e["dec"])).sum()),
              "at_least_two_each_direction_ratio_20_80":len(balanced),"balanced_exposures":int(balanced["n"].sum()),
              "balanced_both_directions_have_decision":int(((balanced["fd"]>0)&(balanced["fd"]<balanced["dec"])).sum())}
    report={"identity_sample":"independent listing hash modulo 16 for both IDs; inclusion probability ~1/256, known disjoint buyers, same category",
            "exposures":summary,"disjoint_panels":conditional_user_pairs()}
    (HERE/"exposure_audit.json").write_text(json.dumps(report,indent=2)+"\n");print(report,flush=True)


if __name__=="__main__":main()
