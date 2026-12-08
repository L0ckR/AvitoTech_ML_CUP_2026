from pathlib import Path
import json
from collections import defaultdict

import numpy as np
import polars as pl

from experiments.neural_hypotheses_20261117.joint_analysis import holm, paired_statistics
from experiments.neural_fulltrain_20261117.compare import (
    KEYS, SEEDS, checked_scores, digest, ordinal, paired_bootstrap, per_feed_ndcg,
)

HERE=Path(__file__).resolve().parent
RAW=Path("/tmp/avito-model-plan/real_val/impressions")
ROOT=Path("/tmp/avito-fulltrain")
R02=ROOT/"results/train-r02"
LATE=ROOT/"target-039-results"
FIT,TUNE=1790110848,1790233728
PRIMARY="two_peer_votes_on_r02_disagreement"
SEED=666

def data():
    raw=pl.scan_parquet(sorted(RAW.glob("*.parquet"))).filter(pl.col("timestamp")>FIT)
    meta=raw.select(
        "feed_id","user_id",(pl.col("timestamp")<=TUNE).alias("tuning"),
        pl.col("history__category_id").list.len().alias("history"),
    ).sort("feed_id").collect()
    expected=raw.select("feed_id","item_id","target","category_id",
        (pl.col("timestamp")<=TUNE).alias("tuning")).explode("item_id","target","category_id").with_columns(
        pl.col(KEYS).cast(pl.Int64),pl.col("target").cast(pl.Int8)).sort(KEYS).collect()
    assert len(expected)==662210 and len(meta)==6880 and int(meta["tuning"].sum())==2069
    return meta,expected

def checked_custom(file, keys, fields):
    rows=pl.read_parquet(file).with_columns(pl.col(KEYS).cast(pl.Int64),pl.col("target").cast(pl.Int8)).sort(KEYS)
    assert rows.select(*KEYS,"target","tuning").equals(keys.select(*KEYS,"target","tuning")), file
    values=rows.select(fields).to_numpy()
    assert np.isfinite(values).all(), file
    return values.sum(1)

def report_diff(delta, mask, unit):
    sub=delta[mask]
    return {"global_contribution_within_wave":float(sub.sum()/len(delta)),**paired_bootstrap(sub,unit[mask])}

def main():
    protocol=json.loads((HERE/"protocol.json").read_text())
    meta,keys=data()
    feed,item,y,category=(keys[n].to_numpy() for n in (*KEYS,"target","category_id"))
    ids, starts, sizes=np.unique(feed,return_index=True,return_counts=True)
    assert np.array_equal(ids,meta["feed_id"].to_numpy())
    y=y.astype(np.float64)
    k=np.add.reduceat(y,starts).astype(int)
    group=np.repeat(np.arange(len(ids)),sizes)
    discounts=1/np.log2(np.arange(sizes.max())+2)
    idcg=np.r_[0.0,discounts.cumsum()][k]
    assert (idcg>0).all()
    raw_r02=checked_scores(R02/"ensemble-validation.parquet",keys,labels=True)["score"].to_numpy()
    src={
      "depth2": (LATE/"depth-039/runs/depth2/validation_predictions.parquet",["score"]),
      "catboost_position": (Path("/tmp/avito-ml-cup-2026/scale-position-r01/validation_predictions.parquet"),["catboost_position"]),
      "interaction_broad_selected": (LATE/"late-interaction-resume-039-validation/runs/broad/validation_predictions.parquet",["score"]),
      "interaction_conditional_epoch0": (Path("/tmp/avito-target039/interaction-components.parquet"),["conditional_backbone","conditional_interaction"]),
    }
    assert list(src)==protocol["peers"]
    q={label:ordinal(feed,item,checked_custom(path,keys,fields)) for label,(path,fields) in src.items()}
    rseeds=[ordinal(feed,item,checked_scores(R02/f"seed-{seed}/validation_predictions.parquet",keys,labels=True)["score"].to_numpy()) for seed in SEEDS]
    assert np.array_equal(raw_r02,ordinal(feed,item,sum(rseeds)))
    rsort=np.lexsort((item,-raw_r02,feed))
    first=rsort[starts]
    d0=y[first]
    positions=(np.repeat(sizes,sizes)-raw_r02).astype(np.int32)
    assert (positions[first]==0).all()
    _, baseline=per_feed_ndcg(feed,y,raw_r02)
    seedwinner=np.stack([np.lexsort((item,-rank,feed))[starts] for rank in rseeds],axis=1)
    disagree=(seedwinner!=seedwinner[:,0,None]).any(1)
    hist=meta["history"].to_numpy()
    early=meta["tuning"].to_numpy()
    users=meta["user_id"].to_numpy()
    users=np.where(users>0,users,-ids-1)
    def swap(chosen):
        return (y[chosen]-d0)*(discounts[0]-discounts[positions[chosen]])/idcg

    heads={n:np.lexsort((item,-r,feed)) for n,r in q.items()}
    positions_at_top5=np.array([np.stack([seq[starts+j] for j in range(5)],axis=-1) for seq in heads.values()])
    candidate_top5=np.moveaxis(positions_at_top5,0,1).reshape(len(ids),-1)
    top1={name:seq[starts] for name,seq in heads.items()}
    top3_values={}
    top1_values={name:swap(win) for name,win in top1.items()}
    for name, seq in heads.items():
        drawn=np.stack([seq[starts+j] for j in range(3)],axis=-1)
        slate=rsort.copy()
        for i,(begin,size) in enumerate(zip(starts,sizes)):
            maybe=drawn[i]
            old=rsort[begin:begin+size]
            after=np.r_[maybe, old[~np.isin(old,maybe)]]
            assert len(after)==size
            slate[begin:begin+size]=after
        ordered_ranks=np.repeat(sizes,sizes)-np.arange(len(feed))+np.repeat(starts,sizes)
        new=np.empty_like(raw_r02)
        new[slate]=ordered_ranks
        top3_values[name]=per_feed_ndcg(feed,y,new)[1]-baseline
    proposals=np.stack(list(top1.values()),1)
    peers_agree=(proposals[:,:,None]==proposals[:,None,:]).sum(2)
    votes=peers_agree.max(1)
    winner=proposals[np.arange(len(ids)),peers_agree.argmax(1)]
    tied=((peers_agree==votes[:,None]) & (proposals!=winner[:,None])).any(1)
    accessible=~tied&(votes>=2)&disagree
    fixedvote=np.where(accessible,winner,first)
    vote_swap=swap(fixedvote)
    variants={**{f"top1_{n}": (top1_values[n],win) for n,win in top1.items()},
              PRIMARY:(vote_swap,fixedvote)}
    def negative_control(chosen):
        idx=np.flatnonzero(chosen!=first)
        chosen_depth=positions[chosen]
        untouched=chosen_depth.copy()
        strata=defaultdict(list)
        for i in idx:
            strata[(bool(early[i]),int(sizes[i]),bool(disagree[i]))].append(i)
        generator=np.random.default_rng(SEED)
        ds=np.zeros(len(ids))
        movable=0
        for group_ids in strata.values():
            if len(group_ids)>1:
                movable+=len(group_ids)
        for _ in range(48):
            for group_ids in strata.values():
                untouched[group_ids]=generator.permutation(chosen_depth[group_ids])
            ds+=swap(rsort[starts+untouched])
        return ds/48, len(idx), movable

    own5=np.stack([rsort[starts+j] for j in range(5)],axis=-1)
    group_label=y[rsort]
    ideals={}
    for prefix in (3,5,10):
        caps=np.minimum(sizes,prefix)
        value=np.zeros(len(ids))
        for i,(start,n) in enumerate(zip(starts,caps)):
            head=group_label[start:start+n]
            value[i]=(((np.sort(head)[::-1]-head)*discounts[:n]).sum())/idcg[i]
        ideals[f"r02_top{prefix}_truth_reorder"]=value
    candidate_gains=(y[candidate_top5]-d0[:,None])*(discounts[0]-discounts[positions[candidate_top5]])/idcg[:,None]
    own_gains=(y[own5]-d0[:,None])*(discounts[0]-discounts[positions[own5]])/idcg[:,None]
    any_gains=(y-d0[group])*(discounts[0]-discounts[positions])/idcg[group]
    ideals["own_top5_truth_swap"]=np.maximum(own_gains.max(1),0)
    ideals["peer_top5_truth_swap"]=np.maximum(candidate_gains.max(1),0)
    ideals["peer_and_own_top5_truth_swap"]=np.maximum(ideals["peer_top5_truth_swap"],ideals["own_top5_truth_swap"])
    ideals["any_candidate_truth_swap"]=np.maximum(np.maximum.reduceat(any_gains,starts),0)
    ideals["best_offered_fixed_top1_or_top3"]=np.maximum(np.stack(list(top1_values.values())+list(top3_values.values())).max(0),0)
    assert np.all(ideals["any_candidate_truth_swap"]>=ideals["peer_and_own_top5_truth_swap"]-1e-12)
    segment={
       "length_le50":sizes<=50,"length_51_119":(sizes>=51)&(sizes<120),"length_ge120":sizes>=120,
       "history_0":hist==0,"history_1_31":(hist>=1)&(hist<32),"history_ge32":hist>=32,
       "single_positive":k==1,"multiple_positive":k>1,
       "r02_top1_disagree":disagree,"r02_top1_unanimous":~disagree,
    }
    summaries={}
    controls={name:negative_control(chosen) for name,(delta,chosen) in variants.items()}
    for label,wave in (("early",early),("late",~early)):
        result={"baseline_ndcg":float(baseline[wave].mean()),"baseline_top1_precision":float(d0[wave].mean())}
        full={}
        for name,(delta,win) in variants.items():
            shuffled,edited,movable=controls[name]
            full[name]={
                "delta":paired_bootstrap(delta[wave],users[wave]),"vs_rank_depth_permutation":paired_bootstrap((delta-shuffled)[wave],users[wave]),
                "permuted_delta":float(shuffled[wave].mean()),"changes":int((win[wave]!=first[wave]).sum()),
                "gain_mass":float(np.maximum(delta[wave],0).mean()),"loss_mass":float(np.maximum(-delta[wave],0).mean()),
                "same_category_share_in_changes":float((category[win[wave]][win[wave]!=first[wave]]==category[first[wave]][win[wave]!=first[wave]]).mean()),
            }
        result["fixed_swaps"]=full
        result["fixed_top3"]={name:paired_bootstrap(delta[wave],users[wave]) for name,delta in top3_values.items()}
        result["oracles"]={name:{"delta":float(val[wave].mean()),"improvable_feeds":int((val[wave]>0).sum())} for name,val in ideals.items()}
        result["segments"]={}
        for label_seg,groups in segment.items():
            mask=wave&groups
            result["segments"][label_seg]={
              "feeds":int(mask.sum()),"share":float(mask.sum()/wave.sum()),
              "r02_top1_precision":float(d0[mask].mean()),
              **{name:{"conditional_delta":float(val[mask].mean()),"global_contribution":float(val[mask].sum()/wave.sum())}
                for name,val in ideals.items()},
              "empirical_top1_global_contributions":{name:float(val[0][mask].sum()/wave.sum()) for name,val in variants.items()},
              "empirical_top3_global_contributions":{name:float(val[mask].sum()/wave.sum()) for name,val in top3_values.items()},
            }
        summaries[label]=result
    def matched_triplets(seq):
        initial=np.arange(3)
        depths=positions[np.stack([seq[starts+j] for j in range(3)],axis=-1)]
        by_group=defaultdict(list)
        for i in np.flatnonzero((depths!=initial[None]).any(1)):
            by_group[(bool(early[i]),int(sizes[i]),bool(disagree[i]))].append(i)
        out=np.zeros(len(ids))
        rng=np.random.default_rng(SEED)
        for (_,n,_), members in by_group.items():
            ix=np.asarray(members)
            coordinates=np.arange(n)[None]+starts[ix,None]
            labels=y[rsort[coordinates]]
            before=labels@discounts[:n]
            bunch=np.broadcast_to(np.arange(n),(len(ix),n))
            base_depths=depths[ix]
            total=np.zeros(len(ix))
            for _ in range(48):
                layout=bunch.copy()
                layout[np.arange(len(ix))[:,None],base_depths[rng.permutation(len(ix))]]=np.arange(-3,0)
                sequence=np.argsort(layout,kind="stable",axis=1)
                total+=(np.take_along_axis(labels,sequence,axis=1)@discounts[:n]-before)/idcg[ix]
            out[ix]=total/48
        return out

    length_test=[]
    for source, planned in top3_values.items():
        scrambled=matched_triplets(heads[source])
        for segment_name in ("length_le50","length_51_119","length_ge120"):
            compare={}
            for wave_name, wave in (("early",early),("late",~early)):
                mask=wave&segment[segment_name]
                compare[wave_name]={
                   "vs_r02":paired_statistics(planned[mask],users[mask]),
                   "vs_shuffled_same_triplet_depths":paired_statistics((planned-scrambled)[mask],users[mask]),
                   "shuffled_ndcg_delta":float(scrambled[mask].mean()),
                }
            length_test.append({"peer":source,"stratum":segment_name,"waves":compare})
    for base in ("vs_r02","vs_shuffled_same_triplet_depths"):
        worst_p=[max(trial["waves"][wave][base]["p_signflip_two_sided"] for wave in ("early","late")) for trial in length_test]
        for trial,p_value in zip(length_test,holm(worst_p)):
            both_positive=all(trial["waves"][wave][base]["delta_ndcg"]>0 for wave in ("early","late"))
            trial[base+"_replication_holm_p"]=float(p_value if both_positive else 1)
    out={"top3_length_strata_with_matched_triplet_controls":length_test,"protocol_sha256":digest(HERE/"protocol.json"),"peer_sources":{name:{"path":str(path),"fields":fields,"sha256":digest(path)} for name,(path,fields) in src.items()},
         "whole_validation_matched_shuffles":{name:{"changed":v[1],"movable":v[2]} for name,v in controls.items()},"splits":summaries}
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({name:{"top1":{k:v["delta"]["delta_ndcg"] for k,v in val["fixed_swaps"].items()},
             "top3":{k:v["delta_ndcg"] for k,v in val["fixed_top3"].items()},
             "oracles":val["oracles"]} for name,val in summaries.items()}),flush=True)

if __name__=="__main__":
    main()
