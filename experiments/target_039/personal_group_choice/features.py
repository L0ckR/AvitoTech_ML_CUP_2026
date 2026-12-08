"""Construct head-to-head recent-history features for real and sham histories."""
import json
from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.group_error_budget.inputs import DEFAULT as GROUPS
from experiments.target_039.group_error_budget.group_duel_support import TRAIN, VAL, BOOK, NODES
from research.semantic_ids_20261118.quantize import unit, assign, load_vectors

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-personal-group-choice")
DUELS = GROUPS.parent / "production_duels.parquet"
HORIZON = 64
FIELDS = ["f1","f2","f3","f4","f5"]
ID, CAT, IX = "item_id", "category_id", "item_id__embedding_idx"
HIST = ["history__"+s for s in (ID,CAT,IX,"event_type","event_source")]
META = ["feed_id","user_id","timestamp"]
NAMES = [
    "last_cos","max4","max16","max64","cos_half4","cos_half16","top3_mean",
    "node_half8","cat_half8","same_node_last","similar85_half8",
    "type1_max","type_gt1_max","type_gt1_cos_half8",
    "source0_cos_half8","source1_cos_half8","source2plus_cos_half8",
    "win_half4","win_half16","win_tanh_half8","type_gt1_win_half8"
]


def build_code_lookup(rows, vectors, centers):
    values = np.unique(rows[rows >= 0])
    codes = np.full(len(values),-1,np.int16)
    for start in range(0,len(values),8192):
        ix=values[start:start+8192]
        vec=unit(vectors[ix])
        codes[start:start+len(ix)]=np.where(vec.any(1),assign(vec,centers),-1)
    return values,codes


def nodes(ix, ids, categories, codebook):
    keys,codes = codebook
    out=np.full(len(ix),-1,np.int32)
    ok=(ix>=0)&(ids>0)&(categories>=0)&(categories<NODES//64)
    k=codes[np.searchsorted(keys,ix[ok])]
    out[ok]=np.where(k>=0,categories[ok].astype(np.int32)*64+k,-1)
    return out


def donor_mapping(path, roster, allowed_bank):
    """Draw one previous history per feed; condition only on pre-show quantities."""
    all_meta=(pl.scan_parquet(str(path/"impressions/*.parquet")).select(
        *META, pl.col(HIST[0]).list.len().clip(0,HORIZON).alias("hist_len"),
        pl.col(CAT).list.eval(pl.element().mode().min()).list.first().alias("modal_category"),
    ).sort("timestamp","feed_id").collect())
    feed=all_meta["feed_id"].to_numpy()
    user=all_meta["user_id"].to_numpy()
    clock=all_meta["timestamp"].to_numpy()
    cats=all_meta["modal_category"].to_numpy()
    length_bin=np.searchsorted([0,3,8,16,32],all_meta["hist_len"].to_numpy())
    wanted=np.isin(feed,roster)
    eligible=(user>0)&allowed_bank(all_meta)
    pools=defaultdict(lambda:deque(maxlen=128))
    rng=np.random.default_rng(20261120)
    chosen,tiers={},{}
    def strata(i):
        return [(int(cats[i]),int(length_bin[i])), (-1,int(length_bin[i])), (-2,-2)]
    for _,it in groupby(range(len(feed)),key=clock.__getitem__):
        batch=list(it)
        for i in batch:
            if not wanted[i]:
                continue
            picked=-1
            level=3
            for level,key in enumerate(strata(i)):
                options=pools.get(key)
                if not options:
                    continue
                # IDs of anonymous recipients cannot be matched; use known donors only.
                options=np.asarray(options)
                other=options[user[options]!=user[i]]
                if len(other):
                    picked=int(rng.choice(other))
                    break
            if picked>=0 and not (clock[picked]<clock[i] and user[picked]>0 and user[picked]!=user[i]):
                raise ValueError("History donor shares identity or is not in the past")
            chosen[int(feed[i])]=int(feed[picked]) if picked>=0 else -1
            tiers[int(feed[i])]=level if picked>=0 else 3
        for i in batch:
            if eligible[i]:
                for key in strata(i): pools[key].append(i)
    if len(chosen)!=len(roster):
        raise ValueError("Incomplete donor coverage")
    metadata={int(f):(int(u),int(t)) for f,u,t in all_meta.select(META).iter_rows()}
    return chosen,tiers,metadata


def heads(split, path, vectors, centers):
    prod=split=="production"
    duels=pl.read_parquet(DUELS) if prod else None
    archive=pl.read_parquet(GROUPS) if not prod else None
    ids=(duels if prod else archive)["feed_id"].unique().cast(pl.Int32)
    fields=[ID,CAT,IX,*FIELDS]+(["pos"] if prod else [])
    raw=(pl.scan_parquet(str(path/"impressions/*.parquet")).filter(pl.col("feed_id").is_in(ids.implode()))
         .select("feed_id",*fields).explode(*fields)
         .with_columns(pl.col("feed_id",ID).cast(pl.Int64)).collect())
    numeric=raw.select(*[ ((pl.col(k).rank("average").over("feed_id")-.5)/pl.len().over("feed_id")).cast(pl.Float32)
                        .alias(k) for k in FIELDS])
    raw=raw.drop(FIELDS).hstack(numeric)
    if prod:
        ix=raw[IX].to_numpy()
        c=build_code_lookup(ix,vectors,centers)
        g=nodes(ix,raw[ID].to_numpy(),raw[CAT].to_numpy(),c)
        raw=(raw.with_columns(pl.Series("group_key",g)).filter(pl.col("group_key")>=0)
             .rename({"pos":"rank"}).with_columns(pl.lit(-1).cast(pl.Int8).alias("wave")))
    else:
        extra=archive.select("feed_id",ID,"rank","wave","group_key",pl.col(CAT).alias("check_cat"))
        raw=raw.join(extra,on=["feed_id",ID],how="inner",validate="1:1")
        if len(raw)!=len(archive) or not (raw[CAT]==raw["check_cat"]).all():
            raise ValueError("Unaligned R group/item archive")
    h=(raw.sort("feed_id","rank").group_by("feed_id","group_key",maintain_order=True)
       .agg(pl.col("rank",ID,CAT,IX,"wave",*FIELDS).first(),pl.len().alias("size")))
    if not prod:
        h=h.filter(pl.col("rank").rank("ordinal").over("feed_id")<=5)
    h=h.sort("feed_id","group_key").with_row_index("head_index")
    key=h.select("feed_id","group_key","head_index")
    if prod:
        rawpairs=duels.select(pl.col("feed_id").cast(pl.Int64),
                              pl.min_horizontal("node","other_node").alias("a"),
                              pl.max_horizontal("node","other_node").alias("b"),
                              pl.when(pl.col("node")<pl.col("other_node")).then(pl.col("target"))
                                .otherwise(1-pl.col("target")).alias("target_a"),
                              pl.col("pos"),pl.col("gap"))
        pairs=(rawpairs.join(key.rename({"group_key":"a","head_index":"ha"}),on=["feed_id","a"],validate="m:1")
               .join(key.rename({"group_key":"b","head_index":"hb"}),on=["feed_id","b"],validate="m:1")
               .sort("feed_id","a","b"))
        if len(pairs)!=len(duels) or pairs.select(pl.struct("feed_id","a","b").n_unique()).item()!=len(duels):
            raise ValueError("Archived real choices not recovered uniquely")
        ha,hb=pairs["ha"].to_numpy(),pairs["hb"].to_numpy()
        r=h["rank"].to_numpy().astype(int)
        np.testing.assert_array_equal(np.minimum(r[ha],r[hb]),pairs["pos"])
        np.testing.assert_array_equal(abs(r[ha]-r[hb]),pairs["gap"])
    else:
        pairs=(key.rename({"group_key":"a","head_index":"ha"}).join(
            key.rename({"group_key":"b","head_index":"hb"}),on="feed_id").filter(pl.col("a")<pl.col("b"))
            .sort("feed_id","a","b"))
    return h,pairs


def history_bank(path,requested,vectors,centers):
    chosen=pl.Series(sorted(requested),dtype=pl.Int32)
    h=(pl.scan_parquet(str(path/"impressions/*.parquet")).filter(pl.col("feed_id").is_in(chosen.implode()))
       .select("feed_id",*[pl.col(c).list.head(HORIZON) for c in HIST]).sort("feed_id").collect())
    counts=h[HIST[0]].list.len().to_numpy()
    for c in HIST[1:]:
        np.testing.assert_array_equal(counts,h[c].list.len().to_numpy())
    cols=[h[c].explode(empty_as_null=False).to_numpy() for c in HIST]
    item,cat,ix,event,source=cols
    code=nodes(ix,item,cat,build_code_lookup(ix,vectors,centers))
    starts=np.r_[0,counts.cumsum()]
    result={}
    for f,lo,hi in zip(h["feed_id"],starts[:-1],starts[1:],strict=True):
        slots=np.arange(lo,hi,dtype=np.int64)
        slots=slots[code[slots]>=0]
        # In newest-first order retain the most recent event for each distinct listing.
        if len(slots):
            _,first=np.unique(item[slots],return_index=True)
            slots=slots[np.sort(first)]
        result[int(f)]=(ix[slots],cat[slots],code[slots],event[slots],source[slots],slots-lo)
    if set(result)!=requested:
        raise ValueError("Missing donor or recipient history")
    return result


def pair_history(v, groups, categories, a, b, hist, table):
    if hist is None or not len(hist[0]):
        return np.zeros((len(a),len(NAMES)),np.float32)
    ix,cat,node,event,source,position=hist
    cos=v @ unit(table[ix]).T
    # Nonexistent candidate embedding cannot supply a cosine.
    cat_match=categories[:,None]==cat
    node_match=groups[:,None]==node
    decay={h:np.exp2(-position/h) for h in (4,8,16)}
    def mean(value,h,mask=True):
        w=decay[h]*mask
        return value @ w / max(w.sum(),1.e-10)
    def maximum(mask):
        return cos[:,mask].max(axis=1) if np.any(mask) else np.zeros(len(v))
    features=[cos[:,0],maximum(position<4),maximum(position<16),maximum(position<64),
              mean(cos,4),mean(cos,16),np.sort(cos,axis=1)[:,-3:].mean(axis=1),
              mean(node_match,8),mean(cat_match,8),node_match[:,0],
              mean(cos>=.85,8),maximum(event==1),maximum(event>1),mean(cos,8,event>1),
              mean(cos,8,source==0),mean(cos,8,source==1),mean(cos,8,source>=2)]
    side=np.column_stack(features)
    margin=cos[a]-cos[b]
    wins=np.sign(margin)
    extra=[mean(wins,4),mean(wins,16),mean(np.tanh(5*margin),8),mean(wins,8,event>1)]
    return np.column_stack([side[a]-side[b],*extra]).astype(np.float32)


def materialize(split):
    prod=split=="production"
    path=TRAIN if prod else VAL
    centers=np.load(BOOK)["first"]
    table=load_vectors(path)
    h,pairs=heads(split,path,table,centers)
    f,starts,sizes=np.unique(pairs["feed_id"].to_numpy(),return_index=True,return_counts=True)
    if prod:
        blocked=pl.scan_parquet(str(VAL/"impressions/*.parquet")).select("user_id").unique().collect()["user_id"].to_numpy()
        allow=lambda meta:~np.isin(meta["user_id"].to_numpy(),blocked)
    else:
        fit_feeds=pl.scan_parquet(GROUPS).filter(pl.col("wave")==0).select("feed_id").unique().collect()["feed_id"].to_numpy()
        allow=lambda meta:np.isin(meta["feed_id"].to_numpy(),fit_feeds)
    donor,tiers,meta=donor_mapping(path,f,allow)
    hist=history_bank(path,set(donor)|{d for d in donor.values() if d>=0},table,centers)
    ha,hb=pairs["ha"].to_numpy(),pairs["hb"].to_numpy()
    ix,cat,g=(h[c].to_numpy() for c in (IX,CAT,"group_key"))
    own=np.zeros((len(pairs),len(NAMES)),np.float32)
    swap=np.zeros_like(own)
    cross_cat=[]
    for fid,start,n in zip(f,starts,sizes,strict=True):
        sl=slice(start,start+n); d=donor[fid]
        if d<0:
            continue  # matched abstention when no earlier known donor exists at the release boundary.
        selected, inverse=np.unique(np.r_[ha[sl],hb[sl]],return_inverse=True)
        iv=ix[selected]
        v=np.zeros((len(iv),table.shape[1]),np.float32)
        v[iv>=0]=unit(table[iv[iv>=0]])
        a,b=inverse[:n],inverse[n:]
        args=(v,g[selected],cat[selected],a,b)
        own[sl]=pair_history(*args,hist[fid],table)
        swap[sl]=pair_history(*args,hist[d],table)
        if len(hist[fid][1]) and len(hist[d][1]):
            cross_cat.append(int(hist[fid][1][0])==int(hist[d][1][0]))
    if not np.isfinite(own).all() or not np.isfinite(swap).all():
        raise ValueError("Nonfinite recent history features")
    frame=pairs.select("feed_id",pl.col("a").alias("group_a"),pl.col("b").alias("group_b"),
                       *(["target_a"] if prod else []))
    f_donor=np.array([donor[k] for k in f],np.int64)
    tag=pl.DataFrame({"feed_id":f,"user_id":[meta[k][0] for k in f],"timestamp":[meta[k][1] for k in f],
                      "donor_feed_id":f_donor,"donor_user_id":[meta[k][0] if k>=0 else -1 for k in f_donor],
                      "donor_timestamp":[meta[k][1] if k>=0 else -1 for k in f_donor]})
    frame=frame.join(tag,on="feed_id",how="left",validate="m:1",maintain_order="left")
    columns={"wave":h["wave"].to_numpy()[ha]}
    for name,ind in [("a",ha),("b",hb)]:
        for source,key in [(ID,"item"),("rank","rank"),("size","size")]:
            columns[key+"_"+name]=h[source].to_numpy()[ind]
    for raw_name in FIELDS:
        values=h[raw_name].to_numpy()
        columns["common_"+raw_name]=values[ha]-values[hb]
    for prefix,matrix in [("own_",own),("swap_",swap)]:
        columns.update({prefix+name:matrix[:,i] for i,name in enumerate(NAMES)})
    frame=frame.hstack(pl.DataFrame(columns))
    if frame.null_count().to_numpy().any() or frame.select(pl.struct("feed_id","group_a","group_b").n_unique()).item()!=len(frame):
        raise ValueError("Invalid pair keys or values")
    out=WORK/(split+".parquet")
    tmp=out.with_suffix(".partial")
    frame.write_parquet(tmp,compression="zstd")
    tmp.replace(out)
    used=f_donor>=0
    lag=np.array([meta[k][1]-meta[donor[k]][1] for k in f if donor[k]>=0])
    report={"rows":len(frame),"feeds":len(f),"sha256":digest(out),"groups_sha256":digest(GROUPS),
            "real_duels_sha256":digest(DUELS),"codebook_sha256":digest(BOOK),
            "history_window_raw":HORIZON,"history_features":NAMES,
            "stateless_recipient_features":[f"common_{k}" for k in FIELDS],
            "recipient_feeds_without_donor":int((~used).sum()),"distinct_donors":len(np.unique(f_donor[used])),
            "donor_lag_seconds_quantiles":np.quantile(lag,[0,.5,1]).tolist(),
            "matching_tier_feed_counts":np.bincount([tiers[k] for k in f],minlength=4).tolist(),
            "known_recipient_feeds":int(sum(meta[k][0]>0 for k in f)),
            "same_latest_history_category_rate":float(np.mean(cross_cat)),
            "changed_history_pair_feature_rows":int((np.abs(own-swap).max(1)>1.e-6).sum()),
            "waves":frame.group_by("wave").agg(pl.len().alias("pairs"),pl.col("feed_id").n_unique().alias("feeds")).sort("wave").to_dicts(),
            "policy":"Use one strictly earlier known donor per feed, distinct from recipient user_id, with prior history. Match on modal category of slate and capped raw history-length bucket, fallback to length then all; sample from up to 128 recent matching snapshots. Production donor pool excludes all known randomized users. Randomized donor pool uses only clean wave-0 snapshots. Both arms have zero history features if no earlier donor. Recipient ID missing precludes certainty about identity."}
    (HERE/(split+"-features.json")).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(split,report["waves"],out,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=["production","randomized"])
    WORK.mkdir(exist_ok=True)
    materialize(parser.parse_args().split)
