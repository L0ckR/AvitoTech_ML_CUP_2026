"""Bound full-val segment means using exact same-cohort observations and binary-NDCG limits."""
import json

import numpy as np
import polars as pl

from . import measure as m


def main():
    with np.load(m.ev.DATA) as archive:
        data=dict(archive)
    read=lambda k: json.loads((m.HERE/k).read_text())
    reference=read("comparison.json")
    bins,excluded,size,pos,_=m.labels(data,read("count-inputs.json"))
    scores=pl.read_parquet(m.HERE/"per-feed.parquet")
    source=scores["mean512"].to_numpy()
    np.testing.assert_array_equal(excluded,scores["excluded_later_snapshot"].to_numpy())
    disc=np.r_[0.,np.cumsum(1/np.log2(np.arange(size.max())+2))]
    worst=(disc[size]-disc[size-pos])/disc[pos]
    all_bins={}
    for name, rows in reference["matching_author_partitions"].items():
        all_bins[name]={}
        for bucket, row in rows.items():
            take=bins[name]==bucket
            missing=excluded & take
            matched=take & ~excluded
            matched_sum=row["G3_TO"]*int(matched.sum())
            lower=(matched_sum + worst[missing].sum())/int(take.sum())
            upper=(matched_sum + int(missing.sum()))/int(take.sum())
            ours=float(source[take].mean())
            all_bins[name][bucket]=dict(all_feeds=int(take.sum()),author_matched=int(matched.sum()),
                author_missing=int(missing.sum()),our_ndcg=ours,G3_TO_mean_bounds=[float(lower),float(upper)],
                full_gap_bounds=[float(lower)-ours,float(upper)-ours],
                contribution_to_all_14423_bounds=[(float(lower)-ours)*take.mean(),(float(upper)-ours)*take.mean()])
    rare=(bins["pos popularity luo (max) [L]"]=="1-10")
    older=(bins["pos cat novelty [L]"]!="last8")
    buried=(bins["pos cat novelty [L]"]=="h>=32")
    overlap={}
    for name,mask in {"rare":rare,"outside_last8":older,"rank33_plus":buried,
                      "rare_and_outside_last8":rare&older,"rare_and_rank33_plus":rare&buried,
                      "rare_or_outside_last8":rare|older}.items():
        row={}
        for label,pop in {"complete":np.ones(len(mask),bool),"author_matched":~excluded,
                          "early":data["early"],"late":data["late"]}.items():
            s=mask&pop
            row[label]=dict(feeds=int(s.sum()),share_of_population=float(s.sum()/pop.sum()),
                own_SWA512=float(source[s].mean()),own_SWA512_minus_mean384=float((source-scores["mean384"].to_numpy())[s].mean()))
        overlap[name]=row
    result=dict(author_missing_feeds=int(excluded.sum()),method="For the unreported validation feeds the lower bound puts all positives last in each actual slate, the upper bound puts them first. No assumptions about transfer from reported feeds or individual G3 scores.",full_val_bins=all_bins,
                overlap_of_diagnostic_segments=overlap,comparison_sha=m.ev.sha(m.HERE/"comparison.json"))
    m.ev.write_report(m.HERE/"full-bin-bounds.json",result)
    print(json.dumps(overlap["rare_and_outside_last8"]["author_matched"]),flush=True)


if __name__=="__main__":
    main()
