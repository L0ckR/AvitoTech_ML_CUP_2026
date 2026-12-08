"""Compare learned true and permuted full-slate contexts in a DeepSets readout."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from experiments.neural_fulltrain_20261117.compare import KEYS, SEEDS, digest, ordinal, paired_bootstrap, per_feed_ndcg
from neural_model import ranking_loss

HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/avito-model-plan/real_val/impressions")
PREPARED = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
CONTEXT = Path("/tmp/avito-target039/learner-context/val")
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
OOF = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1")
P_CACHE = Path("/tmp/avito-observation-neural-039")
FIT_END, TUNE_END = 1790110848, 1790233728
SEED, EPOCHS, BATCH, WIDTH, SAMPLE = 666, 6, 48, 64, 24


def aligned(path, expected, labels=True):
    names = [*KEYS, *(["target"] if labels else [])]
    tab = pl.read_parquet(path).sort(KEYS)
    if not tab.select(names).equals(expected.select(names)) or not tab["score"].is_finite().all():
        raise ValueError(f"Unaligned score source {path}")
    return tab["score"].to_numpy()


def checked_holdout_archive(frame, fit, expected):
    arch = pl.read_parquet(R02/"ensemble-validation.parquet").sort(KEYS)
    if not arch.select(*KEYS, "target", "tuning").equals(
        frame.filter(~fit).select(*KEYS, "target", (pl.col("timestamp") <= TUNE_END).alias("tuning"))
    ):
        raise ValueError("Reference NDCG does not cover the same raw labels")
    np.testing.assert_array_equal(arch["score"], expected[~fit])


def feature_data(trees):
    files = sorted(PREPARED.glob("*.parquet"))
    prepared = pl.read_parquet(files).sort(KEYS)
    expected = (
        pl.scan_parquet(sorted(RAW.glob("*.parquet")))
        .select("feed_id","timestamp","user_id","item_id","category_id","target")
        .explode("item_id","category_id","target").sort(KEYS).collect()
    )
    if not prepared.select(expected.columns).equals(expected):
        raise ValueError("Prepared candidate keys, categories, or labels differ from raw")
    frame = expected
    feed, item, y = (frame[k].to_numpy() for k in (*KEYS, "target"))
    ids, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    times = frame["timestamp"].to_numpy()
    fit = times <= FIT_END
    raw = np.zeros((len(frame), 5), dtype=np.float32)
    rank = np.zeros_like(raw)
    tree_table = pl.read_parquet(trees).sort(KEYS)
    if not tree_table.select(*KEYS,"target").equals(frame.select(*KEYS,"target")):
        raise ValueError("Archived frozen tree scores do not align")
    artifacts = {"trees": digest(trees), "catboost_oof": digest(OOF/"oof_catboost.parquet")}
    for split, mask in (("fit",fit), ("holdout",~fit)):
        keys = frame.filter(mask)
        for j, seed in enumerate(SEEDS):
            path = OOF/f"oof_nn_seed-{seed}.parquet" if split == "fit" else R02/f"seed-{seed}/validation_predictions.parquet"
            raw[mask,j] = aligned(path, keys)
            artifacts[f"{split}-{seed}"] = digest(path)
        raw[mask,3] = aligned(OOF/"oof_catboost.parquet",keys,labels=False) if split == "fit" else tree_table.filter(mask)["catboost"].to_numpy()
        raw[mask,4] = tree_table.filter(mask)["lightgbm"].to_numpy()
        for j in range(5):
            rank[mask,j] = ordinal(feed[mask],item[mask],raw[mask,j])
    if not np.isfinite(raw).all():
        raise ValueError("Source ranker returns missing or invalid scores")
    base = ordinal(feed,item,rank[:,:3].sum(1))
    checked_holdout_archive(frame,fit,base)
    width = np.repeat(sizes,sizes)
    rank_features = (rank - .5)/width[:,None]
    p = (base - .5) / width
    anchor = (0.65 * np.log(p/(1-p))).astype(np.float32)
    robust = np.empty_like(raw)
    for i,n in zip(starts,sizes):
        values = raw[i:i+n]
        lo, hi = np.quantile(values,[.1,.9],axis=0)
        robust[i:i+n] = ((values-np.median(values,axis=0))/np.maximum(hi-lo,1e-6)).clip(-8,8)
    typed = pl.read_parquet(sorted(CONTEXT.glob("*.parquet"))).sort(KEYS)
    if not typed.select(KEYS).equals(frame.select(KEYS)):
        raise ValueError("Candidate/history interactions differ from original feed keys")
    regular = [name for name in prepared.columns if name not in frame.columns]
    history_fields = [name for name in typed.columns if name not in KEYS and not (name.startswith("slate_") or name.startswith("best_neighbor"))]
    checkpoint = json.loads((P_CACHE/"manifest.json").read_text())
    anchor_path = R02/"seed-666/pretrained.pt"
    if digest(anchor_path)!=checkpoint["anchor_sha256"]:
        raise ValueError("Frozen hidden states are not from the original production checkpoint")
    cached_keys = pl.read_parquet(P_CACHE/"validation.parquet").with_row_index("idx").sort(KEYS)
    if not cached_keys.select(*KEYS,"target").equals(frame.select(*KEYS,"target")):
        raise ValueError("Frozen production representations do not align by key/label")
    reprs = np.load(P_CACHE/"validation.npy",mmap_mode="r",allow_pickle=False)
    if reprs.shape!=(len(frame),128):
        raise ValueError("Frozen production representations have the wrong shape")
    numeric = np.column_stack((
        prepared.select(regular).to_numpy(), typed.select(history_fields).to_numpy(),
        rank_features, robust, np.ptp(rank_features[:,:3],axis=1), anchor,
        reprs[cached_keys["idx"].to_numpy()],
    )).astype(np.float32)
    del prepared, raw, robust, rank_features
    if not np.isfinite(numeric).all():
        numeric[~np.isfinite(numeric)] = 0
    # Sample at most 100k fitting candidates for a common numerical normalizer.
    fit_rows = np.flatnonzero(fit)
    chosen = np.random.default_rng(SEED).choice(fit_rows, min(100_000,len(fit_rows)), replace=False)
    center, scale = numeric[chosen].mean(0), numeric[chosen].std(0).clip(1e-5)
    numeric -= center
    numeric /= scale
    np.clip(numeric, -8, 8, out=numeric)
    arrangement = np.lexsort((item,-base,feed))
    nodes = arrangement[starts[:,None] + np.floor((np.arange(SAMPLE)+.5)*sizes[:,None]/SAMPLE).astype(np.int64)]
    waves = np.where(times[starts] <= FIT_END,0,np.where(times[starts]<=TUNE_END,1,2))
    if tuple(np.bincount(waves)) != (7543,2069,4811):
        raise ValueError("Wrong archived validation chronology")
    user = frame["user_id"].to_numpy()[starts].astype(np.int64)
    units = np.where(user>0,user,-1-ids.astype(np.int64))
    fold_table = pl.read_parquet(OOF/"folds.parquet").select("feed_id","fold")
    fit_feeds = pl.DataFrame({"feed_id": ids}, schema={"feed_id": pl.Int32}).join(
        fold_table,on="feed_id",how="left",validate="1:1",maintain_order="left",
    )
    cv = fit_feeds["fold"].fill_null(-1).to_numpy()
    if (cv[waves==0]<0).any() or (cv[waves!=0]!=-1).any():
        raise ValueError("OOF base predictors do not share the official three fit folds")
    artifacts["oof_user_folds"] = digest(OOF/"folds.parquet")
    meta = {
        "feed":feed, "item":item, "y":y, "base":base, "ids":ids, "starts":starts, "sizes":sizes,
        "node_indices":nodes, "waves":waves,"units":units, "history":typed["history_length"].to_numpy()[starts],
        "oof_fold":cv,
    }
    coverage = {
        "fields": {"prepared":regular,"history":history_fields,"raw_peer_families":[*SEEDS,"catboost","lightgbm"],
                   "production_hidden":128}, "candidate_rows":len(frame),"source_hashes":artifacts,
        "input_width":numeric.shape[-1],"fitting_feeds":7543,"early_feeds":2069,"late_feeds":4811,
    }
    return torch.from_numpy(numeric), torch.from_numpy(frame["category_id"].to_numpy().astype(np.int64)), torch.from_numpy(anchor), meta, coverage


def context_donors(meta):
    rng = np.random.default_rng(307)
    size_group = np.digitize(meta["sizes"],[21,51,81,120,181,241])
    history_group = np.digitize(meta["history"],[1,32,128])
    chronology = meta["waves"]*4 + meta["oof_fold"] + 1
    label = chronology*64 + size_group*8 + history_group
    donor = np.arange(len(label))
    fallback_count = 0
    for key in np.unique(label):
        group = np.flatnonzero(label == key)
        if len(group)<2:
            ix = group[0]
            same = np.flatnonzero(
                (chronology==chronology[ix]) & (size_group==size_group[ix]) & (np.arange(len(label))!=ix)
            )
            if not len(same):
                same = np.flatnonzero((chronology==chronology[ix]) & (np.arange(len(label))!=ix))
                gap = abs(meta["sizes"][same] - meta["sizes"][ix])
                same = same[gap==gap.min()]
            donor[ix] = rng.choice(same)
            fallback_count+=1
        else:
            order = rng.permutation(group)
            donor[order] = np.roll(order,1)
    if (donor == np.arange(len(label))).any() or not np.array_equal(chronology[donor],chronology):
        raise ValueError("Placebo donated own context or crossed a time partition / base OOF fold")
    return donor, {
        "n_different":int(len(donor)), "fallback_from_sparse_size_history_bin":fallback_count,
        "same_upstream_oof_fold_for_all_fit_donors":True,
        "same_known_user_donors":int((meta["units"] == meta["units"][donor]).sum()),
        "same_exact_feed_length_fraction":float((meta["sizes"][donor]==meta["sizes"]).mean()),
        "same_history_bin_fraction":float((history_group[donor]==history_group).mean()),
        "median_abs_size_difference":float(np.median(abs(meta["sizes"][donor]-meta["sizes"]))),
    }


class SetCross(nn.Module):
    def __init__(self, width, unbounded=False):
        super().__init__()
        self.unbounded = unbounded
        self.cat = nn.Embedding(128,12,padding_idx=0)
        self.encoder = nn.Sequential(nn.Linear(width+12,WIDTH),nn.LayerNorm(WIDTH),nn.GELU())
        self.attend = nn.Linear(WIDTH,2)
        self.context = nn.Sequential(nn.Linear(4*WIDTH,WIDTH),nn.LayerNorm(WIDTH),nn.GELU())
        self.readout = nn.Sequential(nn.Linear(4*WIDTH,WIDTH),nn.LayerNorm(WIDTH),nn.GELU(),
                                     nn.Dropout(.08),nn.Linear(WIDTH,1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def encode(self, inputs, category):
        return self.encoder(torch.cat((inputs,self.cat(category)),dim=-1))

    def forward(self, x, cat, node, node_cat, anchor):
        candidate = self.encode(x,cat)
        subset = self.encode(node,node_cat)
        weights = self.attend(subset).softmax(1).transpose(1,2)
        attentions = (weights @ subset).flatten(1)
        set_state = self.context(torch.cat((subset.mean(1),subset.max(1).values,attentions),dim=-1))
        set_state = set_state[:,None,:].expand_as(candidate)
        joined = torch.cat((candidate,set_state,candidate*set_state,candidate-set_state),dim=-1)
        proposal = self.readout(joined).squeeze(-1)
        residual = proposal if self.unbounded else .35 * proposal.tanh()
        return anchor + residual, residual


def batches(indices, size, rng=None):
    order = indices[np.argsort(size[indices],kind="stable")]
    if rng is None:
        return [order[i:i+BATCH] for i in range(0,len(order),BATCH)]
    buckets=[rng.permutation(order[i:i+BATCH*4]) for i in range(0,len(order),BATCH*4)]
    order=np.concatenate(buckets)
    chunks=[order[i:i+BATCH] for i in range(0,len(order),BATCH)]
    return [chunks[j] for j in rng.permutation(len(chunks))]


def fit(x, cat, base, meta, context_source, label, unbounded):
    torch.manual_seed(SEED)
    model=SetCross(x.shape[-1], unbounded=unbounded)
    y=torch.from_numpy(meta["y"].astype(np.float32))
    original, heldout=np.flatnonzero(meta["waves"]==0),np.flatnonzero(meta["waves"]>0)
    node_ids=meta["node_indices"][context_source]
    lengths=meta["sizes"]
    start=meta["starts"]

    def pack(feeds):
        n=lengths[feeds]
        r=np.arange(n.max())[None]
        padding=r>=n[:,None]
        rows=start[feeds,None]+np.minimum(r,n[:,None]-1)
        pools=node_ids[feeds]
        return (x[rows],cat[rows],x[pools],cat[pools],base[rows]),y[rows],torch.from_numpy(padding),rows

    with torch.inference_mode():
        model.eval()
        inp,_,_,_=pack(heldout[:BATCH])
        torch.testing.assert_close(model(*inp)[0],inp[-1],atol=0,rtol=0)
    model.train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.02)
    rng=np.random.default_rng(SEED)
    order=hashlib.sha256()
    epochs=[]
    for epoch in range(EPOCHS):
        total,steps=0.,0
        for feeds in batches(original,lengths,rng):
            order.update(meta["ids"][feeds].tobytes())
            inp,targets,padding,_=pack(feeds)
            optimizer.zero_grad(set_to_none=True)
            scores,residual=model(*inp)
            loss=ranking_loss(scores,targets,padding,kind="listnet") + .02*residual[~padding].square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite matched set loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            total+=len(feeds)*float(loss.detach())
            steps+=1
        epochs.append({"steps":steps,"mean_loss":total/len(original)})
        print(json.dumps({"arm":label,"epoch":epoch+1,**epochs[-1]}),flush=True)
    score = base.numpy().copy()
    model.eval()
    norm=[]
    with torch.inference_mode():
        for feeds in batches(heldout,lengths):
            inp,targets,padding,rows=pack(feeds)
            out,delta=model(*inp)
            valid=~padding.numpy()
            score[rows[valid]]=out.numpy()[valid]
            norm.append(np.abs(delta.numpy()[valid]))
    return score,{"fit_order_sha256":order.hexdigest(),"epochs":epochs,"parameters":sum(p.numel() for p in model.parameters()),
                  "max_abs_holdout_residual":float(np.concatenate(norm).max()),
                  "mean_abs_holdout_residual":float(np.concatenate(norm).mean())}


def assess(meta, scores):
    feed,item,y= (meta[k] for k in ("feed","item","y"))
    sizes,starts=meta["sizes"],meta["starts"]
    width=np.repeat(sizes,sizes)
    rank={"r02":meta["base"],**{name:ordinal(feed,item,vals) for name,vals in scores.items()}}
    report={}
    metrics={}
    for name, r in rank.items():
        metrics[name]={
            "ndcg":per_feed_ndcg(feed,y,r)[1],
            "hit1":np.maximum.reduceat(y*(r==width),starts),
            "hit3":np.maximum.reduceat(y*(r>=width-2),starts),
        }
    for wave,flag in (("early",1),("late",2)):
        whole=meta["waves"]==flag
        report[wave]={}
        for subset,rows in (("full",whole),("short",whole&(sizes<=50))):
            report[wave][subset]={
                "feedback":len(rows[rows]),
                "means":{name:{k:float(value[rows].mean()) for k,value in m.items()} for name,m in metrics.items()},
                "changed_top1_fraction": {
                    name: float(np.maximum.reduceat((proposed==width)&(rank["r02"]!=width),starts)[rows].mean())
                    for name, proposed in rank.items() if name != "r02"
                },
                "contrasts":{
                    f"{child}_vs_{ref}":{
                       k:paired_bootstrap((metrics[child][k]-metrics[ref][k])[rows],meta["units"][rows])
                       for k in ("ndcg","hit1","hit3")
                    } for child,ref in (("true","deranged"),("true","r02"),("deranged","r02"))
                }
            }
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--unbounded",action="store_true")
    parser.add_argument("--threads",type=int,default=6)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    started=time.monotonic()
    x,cat,base,meta,provenance=feature_data(args.trees)
    donor,match=context_donors(meta)
    scores,runs={},{}
    for arm,source in (("deranged",donor),("true",np.arange(len(donor)))):
        scores[arm],runs[arm]=fit(x,cat,base,meta,source,arm,args.unbounded)
    if len({runs[k]["fit_order_sha256"] for k in runs})!=1 or len({runs[k]["parameters"] for k in runs})!=1:
        raise ValueError("True and placebo arms are not budget matched")
    protocol = HERE/("unbounded-protocol.json" if args.unbounded else "protocol.json")
    output = args.output or HERE/("unbounded-results.json" if args.unbounded else "results.json")
    result={"state":"completed","protocol_sha256":digest(protocol),"coverage":provenance, "unbounded":args.unbounded,
            "context_matching":match,"runs":runs,"evaluation":assess(meta,scores),"elapsed_s":time.monotonic()-started}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({wave: {group: x["means"] for group,x in data.items()} for wave,data in result["evaluation"].items()}),flush=True)


if __name__=="__main__":
    main()
