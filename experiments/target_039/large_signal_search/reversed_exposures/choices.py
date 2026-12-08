"""Find two real buyer choices among the exact same two listings, with the ordering reversed."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..market.graph import ROSTER,RAW_VAL
from ..organic_choices.data import snapshots

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-reversed-exposures")
CUT=1789689600
POS_EDGES=[3,7,15,30,60,120]
LEN_EDGES=[25,51,120]
FIELDS=["item_id","category_id","pos","target"]


def stage():
    WORK.mkdir(exist_ok=True)
    paths=sorted(json.loads(ROSTER.read_text()).values())
    chosen,stats=snapshots(paths)
    keep=chosen["feed_id"]
    totals=np.zeros(5,dtype="i8")
    chunks=[]
    for part,path in enumerate(paths):
        d=(pl.scan_parquet(path).filter(pl.col("feed_id").is_in(keep.implode())).select("feed_id","timestamp","user_id",*FIELDS)
           .with_columns(pl.col("pos").list.max().alias("maxpos"),pl.col("item_id").list.len().alias("size")).collect())
        flat=d.explode(FIELDS).filter(pl.col("item_id")>0)
        # Repeated IDs are ambiguous observables for an individual slate and pair.
        flat=flat.filter(pl.len().over("feed_id","item_id")==1)
        pos=flat.filter(pl.col("target")==1)
        neg=flat.filter(pl.col("target")==0)
        t=(pos.join(neg.select("feed_id","category_id",pl.col("item_id").alias("neg_id"),pl.col("pos").alias("neg_pos")),on=["feed_id","category_id"])
           .select("feed_id","timestamp","user_id","size","maxpos","category_id","item_id","pos","neg_id","neg_pos"))
        a,b=t["item_id"].to_numpy(),t["neg_id"].to_numpy()
        lo,hi=np.minimum(a,b),np.maximum(a,b)
        key=(lo.astype(np.uint64)<<np.uint64(32))|hi.astype(np.uint64)
        x,y=t["pos"].to_numpy(),t["neg_pos"].to_numpy()
        a_won=a<b
        slot_a=np.where(a_won,x,y);slot_b=np.where(a_won,y,x)
        result=t.select("feed_id","timestamp","user_id","size","maxpos","category_id").with_columns(pl.Series("key",key),
             pl.Series("a_won",a_won),pl.Series("a_before",slot_a<slot_b),pl.Series("top_pos",np.minimum(x,y)),
             pl.Series("bottom_pos",np.maximum(x,y)))
        out=WORK/f"part-{part:03d}.parquet"
        result.write_parquet(out,compression="zstd")
        chunks.append(str(out))
        totals += [len(d),len(flat),len(pos),len(result),np.sum(x<y)]
    manifest=dict(earliest_real_buyers=int(totals[0]),all_source_candidates=int(totals[1]),source_positives=int(totals[2]),
        within_category_observed_pair_choices=int(totals[3]),earlier_slot_won=int(totals[4]),parts=chunks,sampling="all 128 shards, earliest slate per eligible known buyer")
    (WORK/"manifest.json").write_text(json.dumps(manifest)+"\n")


def audit():
    manifest=json.loads((WORK/"manifest.json").read_text())
    src=pl.scan_parquet(manifest["parts"])
    keys=(src.select("key","a_before").group_by("key").agg(pl.len().alias("count"),pl.col("a_before").sum().alias("forward"))
          .filter((pl.col("forward")>0)&(pl.col("forward")<pl.col("count"))).select("key").collect(engine="streaming"))
    repeated=(src.filter(pl.col("key").is_in(keys["key"].implode())).collect().sort("key","timestamp","feed_id"))
    repeated.write_parquet(WORK/"reverse_choices.parquet",compression="zstd")
    size=repeated["size"].to_numpy()
    slot1=repeated["top_pos"].to_numpy(); slot2=repeated["bottom_pos"].to_numpy()
    t=repeated["timestamp"].to_numpy();u=repeated["user_id"].to_numpy();k=repeated["key"].to_numpy()
    ori=repeated["a_before"].to_numpy();won=repeated["a_won"].to_numpy()
    terminal=(repeated["maxpos"].to_numpy()-slot2<4)
    bins1=np.digitize(slot1,POS_EDGES);bins2=np.digitize(slot2,POS_EDGES);lenbin=np.digitize(size,LEN_EDGES)
    starts=np.r_[0,1+np.flatnonzero(k[1:]!=k[:-1])]; ends=np.r_[starts[1:],len(k)]
    # Each unordered pair has at most one vote per analysis. Clipped at 48h for strict analysis.
    out={n:[] for n in ("broad","nonterminal","matched_slots","matched_48h","matched_48h_near","terminal")}
    for l,r in zip(starts,ends):
        z=np.arange(l,r)
        a=z[ori[z]];b=z[~ori[z]]
        aa=np.repeat(a,len(b));bb=np.tile(b,len(a))
        independent=(u[aa]!=u[bb])&(t[aa]!=t[bb])
        overlap=(bins1[aa]==bins1[bb])&(bins2[aa]==bins2[bb])&(lenbin[aa]==lenbin[bb])
        non=(~terminal[aa])&(~terminal[bb])
        clock=np.abs(t[aa].astype("i8")-t[bb])
        priority=np.lexsort((bb,aa,clock))
        for name,ok in (("broad",independent),("nonterminal",independent&non),("matched_slots",independent&non&overlap),
                        ("matched_48h",independent&non&overlap&(clock<=2*86400)),
                        ("matched_48h_near",independent&non&overlap&(clock<=2*86400)&(slot2[aa]-slot1[aa]<=10)&(slot2[bb]-slot1[bb]<=10)),
                        ("terminal",independent&terminal[aa]&terminal[bb])):
            selected=priority[ok[priority]]
            if len(selected):
                j=selected[0];out[name].append((aa[j],bb[j]))
    report={key:v for key,v in manifest.items() if key!="parts"}
    report["different_orientation_and_decisive_choice_ever"]=len(keys)
    report["real_choice_rows_in_these_pairs"]=len(repeated)
    report["cells"]={}
    for name,rows in out.items():
        tab=np.asarray(rows,dtype="i4").reshape(-1,2)
        left,right=tab.T
        es=won[left];ls=~won[right]  # winner in earlier slot in each observed orientation
        pair_class=np.where(es&ls,0,np.where((~es)&(~ls),1,np.where(es,2,3)))
        ph=np.maximum(t[left],t[right])>=CUT
        summary={}
        for s,mask in (("all",np.ones(len(tab),bool)),("early",~ph),("late",ph)):
            n0,n1,n2,n3=np.bincount(pair_class[mask],minlength=4)
            n=len(tab[mask])
            summary[s]={"unique_listing_pairs":n,"both_choose_earlier_slot":int(n0),"both_choose_later_slot":int(n1),
                "both_choose_item_A":int(n2),"both_choose_item_B":int(n3),"both_choose_same_item":int(n2+n3),
                "winner_changed":int(n0+n1),"position_imbalance_share":float((n0-n1)/n) if n else None,
                "mean_chance_earlier_won":float((2*n0+n2+n3)/(2*n)) if n else None}
        if name=="matched_48h":
            np.savez(WORK/"strict.npz",left=left,right=right,cells=pair_class)
        report["cells"][name]=summary
    (HERE/"choice_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Reverse pairs",report["different_orientation_and_decisive_choice_ever"],"broad",report["cells"]["broad"],"strict",report["cells"]["matched_48h"],flush=True)


if __name__=="__main__":
    if not (WORK/"manifest.json").exists():stage()
    audit()
