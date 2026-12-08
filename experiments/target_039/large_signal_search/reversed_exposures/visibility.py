"""Check how many crossover observations have an action at or beyond both listings."""
import json
import numpy as np
import polars as pl
from .choices import WORK,HERE,ROSTER,CUT


def main():
    panel=pl.read_parquet(WORK/"panel.parquet")
    ds=pl.read_parquet(WORK/"unconditional.parquet")
    fids=pl.concat([panel["feed_id"],ds["feed_id"]]).unique()
    rows=[]
    for path in json.loads(ROSTER.read_text()).values():
        src=(pl.scan_parquet(path).filter(pl.col("feed_id").is_in(fids.implode())).select("feed_id","pos","target")
             .explode("pos","target").filter(pl.col("target")>0).group_by("feed_id").agg(pl.col("pos").max().alias("reached")).collect())
        rows.append(src)
    reached=pl.concat(rows)
    report={}
    panel=(panel.join(reached,on="feed_id",validate="m:1").join(pl.read_parquet(WORK/"support.parquet"),on=["split","key"])
           .with_columns((pl.col("bottom_pos")<=pl.col("reached")).alias("below_positive")))
    assert panel["key"].n_unique()*2==len(panel)
    q=panel.group_by("key","split","supported").agg(pl.col("below_positive").all().alias("both_reached"),
         (pl.col("a_won").first()!=pl.col("a_won").last()).alias("discordant"))
    for name,group in (("all",q),("supported",q.filter(pl.col("supported")))):
        report[name]=group.group_by("split").agg(pl.len(),pl.col("both_reached").sum(),(pl.col("discordant")&pl.col("both_reached")).sum().alias("discordant_reached")).to_dicts()
    # Label-independent sampled products. Fix eligibility using all exposures regardless of responses; then count observed decisions.
    ds=(ds.join(reached,on="feed_id",how="left",validate="m:1").with_columns(pl.max_horizontal("pos","pos2").alias("bottom"),
              (pl.col("pos")<pl.col("pos2")).alias("forward"),pl.when(pl.col("timestamp")<CUT).then(pl.lit("train")).otherwise(pl.lit("held")).alias("period"))
        .filter(pl.col("maxpos")-pl.col("bottom")>=4)
        .with_columns((pl.col("target")+pl.col("target2")==1).alias("decisive"),(pl.col("bottom")<=pl.col("reached")).fill_null(False).alias("verified")))
    c=ds.group_by("pair","period").agg(pl.len().alias("n"),pl.col("forward").sum().alias("f"),pl.col("decisive").sum().alias("dec"),
          (pl.col("verified")&pl.col("decisive")).sum().alias("verified_dec"),
          (pl.col("forward")&pl.col("decisive")&pl.col("verified")).sum().alias("fvd"),
          pl.col("verified").sum().alias("verified_n"),(pl.col("verified")&pl.col("forward")).sum().alias("vf"))
    x=c.filter((pl.col("f")>=2)&(pl.col("n")-pl.col("f")>=2)&((pl.col("f")/pl.col("n")).is_between(.2,.8)))
    report["hash_panel_at_least_2_each_orientation_uncalipered"]=x.group_by("period").agg(pl.len(),pl.col("n").sum(),pl.col("dec").sum(),
           pl.col("verified_dec").sum(),(pl.col("verified_dec")>0).sum().alias("pairs_with_one_observed_choice_when_reached"),
           ((pl.col("fvd")>0)&(pl.col("fvd")<pl.col("verified_dec"))).sum().alias("two_oriented_choices_when_reached"),
           ((pl.col("vf")>0)&(pl.col("vf")<pl.col("verified_n"))).sum().alias("reached_in_both_orientations")).to_dicts()
    (HERE/"visibility.json").write_text(json.dumps(report,indent=2)+"\n");print(report,flush=True)


if __name__=="__main__":main()
