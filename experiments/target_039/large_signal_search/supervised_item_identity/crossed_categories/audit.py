"""Independent opposite-choice and no-buyer-overlap audit from the official raw parquet."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from ..dataset import CACHE
from ..crossed_context.reference import hashfile, TRAIN_ROSTER

HERE=Path(__file__).resolve().parent
WORK=CACHE/"crossed-categories"
CUTOFF=1789689600
TAGS=("early-all","early-near","late-all","late-near")


def main():
    files={int(Path(v).name.split("-")[1]):Path(v) for v in json.loads(TRAIN_ROSTER.read_text()).values()}
    assert set(files)==set(range(512))
    fi=[];people=[];times=[];shards=[]
    for part,path in sorted(files.items()):
        raw=pl.read_parquet(path,columns=["feed_id","user_id","timestamp"])
        fi.append(raw["feed_id"].to_numpy());people.append(raw["user_id"].to_numpy());times.append(raw["timestamp"].to_numpy())
        shards.append(np.full(len(raw),part,"i2"))
    fi,people,times,shards=map(np.concatenate,(fi,people,times,shards))
    assert len(fi)==len(np.unique(fi))==3151208
    mapping=np.full(fi.max()+1,-1,"i4");mapping[fi]=np.arange(len(fi),dtype="i4")
    blocked=[]
    for root in [Path("/tmp/avito-model-plan/real_val"),Path("/tmp/avito-ml-cup-2026/neural-raw/test")]:
        paths=sorted((root/"impressions").glob("*.parquet"));assert len(paths)==64
        blocked.append(pl.read_parquet(paths,columns=["user_id"])["user_id"].to_numpy())
    blocked=np.unique(np.concatenate(blocked));blocked=blocked[blocked>0]
    seen=np.unique(people[(people>0)&(times<CUTOFF)])
    selected=defaultdict(list);vectors=Path("/tmp/avito-ml-cup-2026/neural-raw/train/item_embeddings")
    specs=json.loads((vectors/"data.meta").read_text())
    bank=np.memmap(vectors/"data.memmap",mode="r",dtype=np.int8,shape=tuple(specs["shape"]))
    all_cards={};period_uids=defaultdict(list);examples={}
    for tag in TAGS:
        with np.load(WORK/(tag+".npz")) as z:
            ro=z["roster"];uids=z["uid"];ts=z["time"];item=z["item"];y=z["target"];cat=z["cat"];pos=z["pos"].astype("i4")
            assert np.all(uids>0) and np.array_equal(uids,ro[:,4:]) and len(np.unique(uids))==2*len(ro)
            assert not np.isin(uids,blocked).any() and (ro[:,0]<ro[:,1]).all()
            assert np.unique((ro[:,0].astype("i8")<<32)|ro[:,1].astype("i8")).size==len(ro)
            feed=ro[:,2:4];ix=mapping[feed];assert (ix>=0).all()
            assert np.array_equal(people[ix],uids) and np.array_equal(times[ix],ts)
            late=tag.startswith("late")
            if late:
                assert (ts>=CUTOFF).all() and not np.isin(uids,seen).any()
            else:assert (ts<CUTOFF).all()
            period_uids["late" if late else "early"].append(np.unique(uids))
            assert np.array_equal(item,ro[:,[0,1,1,0]]) and (y==[1,0,1,0]).all()
            assert (cat[:,0]==cat[:,3]).all() and (cat[:,1]==cat[:,2]).all() and (cat[:,0]!=cat[:,1]).all()
            gap1=pos[:,1]-pos[:,0];gap2=pos[:,2]-pos[:,3]
            assert (gap1*gap2>0).all()
            if tag.endswith("-near"):
                assert (abs(gap1)<=10).all() and (abs(gap2)<=10).all()
            rand=np.random.default_rng(219297+len(examples)*321786);q=np.sort(rand.choice(len(ro),min(48,len(ro)),replace=False))
            examples[tag]={k:z[k][q] for k in z.files}
            for i,r in enumerate(ro[q]):
                for user in [0,1]:
                    feed=int(r[2+user]);selected[int(shards[mapping[feed]])].append((tag,i,user,feed))
            all_cards[tag]=dict(quadruples=len(ro),distinct_buyers=2*len(ro),independent_raw_sample=len(q),
                    sample_roster_sha256=hashlib.sha256(ro[q].tobytes()).hexdigest(),source_sha256=hashfile(WORK/(tag+".npz")),
                    time_bounds=[int(ts.min()),int(ts.max())],max_gap_both_shows=int(max(abs(gap1).max(),abs(gap2).max())),
                    maximum_cosine_error=0.,maximum_rank_error=0.)
    assert not np.intersect1d(np.concatenate(period_uids["late"]),np.concatenate(period_uids["early"])).size
    for part,requests in selected.items():
        cols=["user_id","feed_id","timestamp","user_embedding","item_id","target","category_id","item_id__embedding_idx","pos",
              *[f"f{k}" for k in range(1,6)]]
        want={feed for _,_,_,feed in requests}
        got={r["feed_id"]:r for r in pl.scan_parquet(files[part]).filter(pl.col("feed_id").is_in(want))
                                      .select(cols).collect().iter_rows(named=True)}
        assert set(got)==want
        for tag,i,user,feed in requests:
            raw=got[feed];data=examples[tag];r=data["roster"][i]
            assert raw["user_id"]==r[4+user] and raw["timestamp"]==data["time"][i,user]
            us=np.array(raw["user_embedding"],"i1");np.testing.assert_array_equal(us,data["users"][i,user])
            xx=np.column_stack([raw[f"f{k}"] for k in range(1,6)]).astype("f4")
            rank=(rankdata(xx,axis=0,method="average")/len(xx)).astype("f4")
            for j in [2*user,2*user+1]:
                rawid=int(data["item"][i,j]);yy=int(data["target"][i,j]);position=int(data["pos"][i,j])
                candidates=[s for s,k in enumerate(raw["item_id"]) if k==rawid and raw["pos"][s]==position and raw["target"][s]==yy]
                assert len(candidates)==1
                s=candidates[0];end=max(raw["pos"])
                assert 0<position<end and (end>=30 or position!=end-2)
                assert len(xx)==data["size"][i,j] and raw["category_id"][s]==data["cat"][i,j]
                np.testing.assert_array_equal(xx[s],data["x"][i,j])
                re=float(np.max(abs(rank[s]-data["rank"][i,j])));assert re<1e-7
                idx=raw["item_id__embedding_idx"][s];assert idx==data["idx"][i,j]
                vector=bank[idx] if idx>=0 else np.zeros(128,dtype="i1")
                np.testing.assert_array_equal(vector,data["vectors"][i,j])
                prod=np.linalg.norm(us.astype("f8"))*np.linalg.norm(vector.astype("f8"))
                sim=float(us.astype("f8")@vector.astype("f8")/max(1.,prod))
                err=abs(sim-float(data["cos"][i,j]));assert err<1e-7 and bool(prod>0)==data["valid"][i,j]
                all_cards[tag]["maximum_cosine_error"]=max(all_cards[tag]["maximum_cosine_error"],err)
                all_cards[tag]["maximum_rank_error"]=max(all_cards[tag]["maximum_rank_error"],re)
    audit=dict(raw_train_metadata_shards=len(files),raw_official_metadata_shards=128,
          unique_known_train_buyers_before_cutoff=len(seen),excluded_known_official_buyers=len(blocked),
          cutoff=CUTOFF,all_early_vs_late_buyer_overlaps=0,all_late_vs_every_earlier_train_buyer_overlaps=0,
          all_source_vs_official_buyer_overlaps=0,raw_shards_consulted_for_samples=len(selected),sets=all_cards)
    out=HERE/"audit.json";partial=out.with_suffix(".partial");partial.write_text(json.dumps(audit,indent=2)+"\n");partial.replace(out)
    print(audit,flush=True)


if __name__=="__main__":
    main()
