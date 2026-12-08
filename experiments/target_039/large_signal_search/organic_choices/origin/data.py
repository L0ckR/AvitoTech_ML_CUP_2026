"""Recover every organic training target's observed type, source and deduplicated depth."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..data import CUT,H,ROSTER,WORK,snapshots
from experiments.neural_fulltrain_20261117.compare import digest

HERE=Path(__file__).resolve().parent
COVERAGE=HERE.parents[2]/"retrieval/action_coverage/results.json"


def domains(types,sources,mask):
    key=types[mask].astype(np.int32)*128+sources[mask]
    codes,counts=np.unique(key,return_counts=True)
    return {f"{k//128}:{k%128}":int(n) for k,n in zip(codes,counts)}


def comparison(count,outcomes):
    total=sum(count.values()); target=sum(outcomes.values())
    keys=sorted(set(count)|set(outcomes),key=lambda k:-outcomes.get(k,0))
    rows={}
    for k in keys:
        old=count.get(k,0); new=outcomes.get(k,0)
        rows[k]=dict(organic_rows=old,organic_fraction=old/total,recovered_positives=new,positive_fraction=new/target)
    empirical=set(outcomes)
    return {"organic_total":total,"positive_total":target,
        "positive_mass_with_an_organic_domain":sum(n for k,n in outcomes.items() if count.get(k,0))/target,
        "organic_mass_with_a_positive_domain":sum(n for k,n in count.items() if k in empirical)/total,
        "overlap_coefficient_sum_min":sum(min(d["organic_fraction"],d["positive_fraction"]) for d in rows.values()),
        "by_type_and_source":rows}


def run():
    files=sorted(json.loads(ROSTER.read_text()).values(),key=lambda p:Path(p).name)
    assert len(files)==128
    snap,stats=snapshots(files)
    mapping=pl.concat([pl.read_parquet(p,columns=["feed_id"]).with_columns(pl.lit(n).alias("part")) for n,p in enumerate(files)])
    with np.load(WORK/"train.npz") as z:
        uid,item,idx,cat,ts,a,b,held=(z[k] for k in ("uid","item","item_idx","cat","ts","a","b","held"))
    target=pl.DataFrame({"uid":uid,"item":item,"idx":idx,"cat":cat,"ts":ts}).with_row_index("row")
    assert len(target)==3060306 and target.select(pl.struct("uid","item").n_unique()).item()==len(target)
    x=target.join(snap.select("feed_id",pl.col("user_id").alias("uid"),pl.col("timestamp").alias("at")),on="uid",validate="m:1")
    assert len(x)==len(target) and x["ts"].equals(x["at"])
    shards=x.join(mapping,on="feed_id",validate="m:1").partition_by("part",as_dict=True)
    assert sum(map(len,shards.values()))==len(target)
    et=np.full(len(target),-1,dtype=np.int8); src=et.copy(); depth=et.copy()
    original=np.full(len(target),-1,dtype=np.int16); feed=np.full(len(target),-1,dtype=np.int32)
    for n,p in enumerate(files):
        wanted=shards[n,]; lookup=wanted["feed_id"].unique()
        data=(pl.scan_parquet(p).filter(pl.col("feed_id").is_in(lookup.implode())).select("feed_id",*H).collect()
            .with_columns(pl.int_ranges(0,pl.col(H[0]).list.len(),dtype=pl.Int32).alias("origin_position"))
            .explode([*H,"origin_position"]).filter(pl.col(H[0])>0)
            .with_columns(pl.len().over("feed_id",H[0]).alias("repeated"))
            .unique(["feed_id",H[0]],keep="first",maintain_order=True)
            .with_columns((pl.col("feed_id").cum_count().over("feed_id")-1).alias("depth"))
            .rename({H[0]:"item"}).join(wanted.select("feed_id","row","item","idx","cat"),on=["feed_id","item"],validate="1:1"))
        assert len(data)==len(wanted) and data["repeated"].min()==data["repeated"].max()==1
        assert np.array_equal(data["idx"],data[H[1]]) and np.array_equal(data["cat"],data[H[2]])
        assert data["depth"].max()<32
        rows=data["row"].to_numpy()
        assert (et[rows]<0).all()
        et[rows]=data[H[3]].to_numpy(); src[rows]=data[H[4]].to_numpy(); depth[rows]=data["depth"].to_numpy()
        original[rows]=data["origin_position"].to_numpy(); feed[rows]=data["feed_id"].to_numpy()
    assert (et>=0).all() and (src>=0).all() and (depth>=0).all() and (original>=depth).all()
    with np.load(WORK/"audit_sample.npz") as z:
        np.testing.assert_array_equal(depth[z["rows"]],z["depth"])
        np.testing.assert_array_equal(feed[z["rows"]],z["feed"])
        independent_rows=len(z["rows"])
    path=WORK/"origin.npz"
    stage=WORK/"origin.partial.npz"
    np.savez(stage,etype=et,src=src,depth=depth)
    with np.load(stage) as z:
        for k,value in (("etype",et),("src",src),("depth",depth)):np.testing.assert_array_equal(z[k],value)
    stage.replace(path)
    found=json.loads(COVERAGE.read_text())["within_1h"]["recovery"]["positive"]
    outcomes=found["first_type_source_table"]
    assert sum(outcomes.values())==found["items"]
    masks={"all":np.ones(len(et),bool),"source_fit":ts<CUT,"source_hold":ts>=CUT}
    counted={name:domains(et,src,m) for name,m in masks.items()}
    common={k:v for k,v in outcomes.items() if all(int(s)>0 for s in k.split(":"))}
    code=et.astype(int)*128+src
    report=dict(file=str(path),sha256=digest(path),train_sha256=digest(WORK/"train.npz"),source_shards=len(files),
        rows=len(target),uniquely_recovered_source_targets=len(et),known_distinct_users=int(len(np.unique(uid))),
        duplicate_target_ids_in_their_snapshot=0,category_or_embedding_index_mismatches=0,
        unique_row_key=["uid","item"],sidecar_keys=["etype","src","depth"],
        array_order="exact original row order of train.npz, position 0 through 3060305",
        exact_depth_semantics="zero-based distinct positive item IDs, from newest to oldest, matching original sampling",
        depth_histogram=np.bincount(depth,minlength=32).tolist(),
        earliest_snapshot_choice="first by timestamp then feed_id among eligible train shards for this known buyer",
        raw_position_quantiles=np.quantile(original,[0,.25,.5,.75,1]).tolist(),sample_feed_and_depth_replay=independent_rows,
        domains=counted,all_domain_comparison={k:comparison(v,outcomes) for k,v in counted.items()},
        known_type_and_source_positive_comparison={k:comparison(v,common) for k,v in counted.items()},
        first_recovered_appearance_reference={"file":str(COVERAGE.relative_to(HERE.parents[4])),"sha256":digest(COVERAGE),
           "items":found["items"],"first_known_type_and_source":found["first_known_type_and_source"],
           "any_known_type_and_source":found["has_known_type_and_source"],
           "note":"Positive subset with a recoverable next-snapshot event within the one-hour pair procedure; exact competition target mix is unpublished."},
        paired_slices={})
    for name,m in (("fit",~held),("hold",held)):
        l,r=a[m],b[m]
        p={k:int((((et[l]==int(k.split(":")[0]))&(src[l]==int(k.split(":")[1])))&
                  ((et[r]==int(k.split(":")[0]))&(src[r]==int(k.split(":")[1])))).sum()) for k in outcomes}
        report["paired_slices"][name]=dict(pairs=len(l),both_same_domain=int((code[l]==code[r]).sum()),both_in_specified_domain=p)
    (HERE/"data_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(path,len(et),report["known_distinct_users"],report["all_domain_comparison"]["all"]["overlap_coefficient_sum_min"],flush=True)


if __name__=="__main__":run()
