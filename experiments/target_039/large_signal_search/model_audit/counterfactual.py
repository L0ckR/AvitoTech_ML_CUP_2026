"""Recompute a frozen ranker with matched earlier users and tune the weight of personalization."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial import KDTree
from scipy.stats import rankdata
import torch

from experiments.neural_fulltrain_20261117.compare import ordinal, per_feed_ndcg
from experiments.target_039.position_permutation.refit import train
from experiments.target_039.position_permutation.mid_refit.evaluate import reference
from features import _unit_vectors, _history_features
from neural_data import collate_feeds
from neural_train import FIT_END
from experiments.target_039.learner.fit import OOF

HERE = Path(__file__).resolve().parent
SCRATCH = Path("/tmp/avito-personalization-counterfactual")
ARMS = ("own", "buyer_a", "buyer_b")


def donor_pairs(data, held, cat, user, item, source_end=FIT_END):
    sizes = np.diff(data.offsets)
    hsize = np.diff(data.history_offsets)
    uk = data.feeds["user_id"].to_numpy()
    times = data.feeds["timestamp"].to_numpy()
    fit = np.flatnonzero((times <= source_end) & ((uk == 0) | ~np.isin(uk, uk[held])))
    hist = np.array([np.bincount(cat[l:r], minlength=54) for l,r in zip(data.offsets[:-1],data.offsets[1:])])
    major = hist.argmax(1)
    fields = np.column_stack((np.log1p(sizes), np.log1p(hsize), hist.max(1)/sizes, np.log1p((hist>0).sum(1)),
                              np.log1p(np.linalg.norm(user,axis=1))))
    fields = fields / fields[fit].std(0).clip(.01)
    rng = np.random.default_rng(202611205)
    result = np.full((len(data),2), -1, dtype=np.int32)
    for c in np.unique(major[held]):
        src = fit[major[fit]==c]
        if len(src)<32:
            src = fit
        dst = held[major[held]==c]
        _,idx = KDTree(fields[src]).query(fields[dst], k=32)
        for row,near in zip(dst,src[idx]):
            a = rng.choice(near)
            remain = near[(near != a) & ((uk[a]==0) | (uk[near]!=uk[a]))]
            if not len(remain):
                remain=src[(src!=a) & ((uk[a]==0)|(uk[src]!=uk[a]))]
            result[row] = (a, rng.choice(remain))
    assert times[result[held]].max() < times[held].min()
    assert np.all((uk[held,None]==0)|(uk[result[held]]!=uk[held,None]))
    return result


def evaluate(device, limit, cross=False, fold=None):
    train.set_libraries(device)
    state = train.load_state(666) if fold is None else torch.load(OOF/f"oof-nn-seed-666-fold-{fold}.pt",
                            map_location="cpu", weights_only=True)
    model = train.model_from(state,device).eval()
    data, held = train.prepare_validation(state)
    source_end=FIT_END
    if fold is not None:
        foldmap=pl.read_parquet(OOF/"folds.parquet")
        source_end=int(np.quantile(foldmap["timestamp"].to_numpy(),.2))
        future_users=data.feeds.filter((pl.col("timestamp")>FIT_END)&(pl.col("user_id")>0))["user_id"]
        valid=foldmap.filter((pl.col("fold")==fold)&(pl.col("timestamp")>source_end)&
                             ~pl.col("user_id").is_in(future_users.implode()))
        held=np.flatnonzero(np.isin(data.feeds["feed_id"].to_numpy(),valid["feed_id"]))
    if limit:
        held=held[-limit:]
    data.set_normalization(state["normalization"])
    col={v:i for i,v in enumerate(data.feature_names)}
    cat=data.category.numpy()
    users=data.users.numpy()
    item=data.keys["item_id"].to_numpy()
    ts=data.feeds["timestamp"].to_numpy()
    raw=pl.read_parquet(str(train.VAL / "impressions/*.parquet"),
                        columns=["timestamp","feed_id","history__item_id","history__category_id","history__item_id__embedding_idx"]).sort("timestamp","feed_id")
    assert raw["feed_id"].equals(data.feeds["feed_id"])
    donors=donor_pairs(data, held,cat,users,item,source_end)
    meta=json.loads((train.VAL / "data.meta").read_text())
    emb=np.memmap(train.VAL/"data.memmap",mode="r",dtype=meta["dtype"],shape=tuple(meta["shape"]))
    raw_history=raw.select("history__item_id","history__category_id","history__item_id__embedding_idx").to_dicts()
    mean,sd=(x.numpy() for x in data.normalization)
    def example(i,d,u=None,check=False):
        u=d if u is None else u
        base=data[int(i)]
        hist=slice(data.history_offsets[d],data.history_offsets[d+1])
        base["user_embedding"]=data.users[u]
        base["history_embeddings"]=data.history_items[hist].float()
        for name,x in data.history_codes.items():
            base["history_"+name]=x[hist]
        idx=slice(data.offsets[i],data.offsets[i+1])
        it=data.items[idx].numpy().astype(np.float32)
        unit=_unit_vectors(it,np.linalg.norm(it,axis=1))
        h=raw_history[d]
        fields=_history_features(dict(**h,item_id=item[idx],category_id=cat[idx]),unit,emb)
        for name,value in (("embedding_dot",it@users[u]),("embedding_cosine",unit@_unit_vectors(users[u],np.linalg.norm(users[u])))):
            fields[name]=value
            fields[name+"_feed_rank"]=rankdata(value,method="average")/len(value)
            fields[name+"_feed_diff"]=value-float(value.mean(dtype=np.float64))
        numeric=base["candidate_features"].numpy().copy()
        for name,v in fields.items():
            j=col[name]
            new=np.clip((v-mean[j])/sd[j],-10,10)
            if check:
                np.testing.assert_allclose(numeric[:,j],new,rtol=.003,atol=.005,err_msg=name)
            numeric[:,j]=new
        base["candidate_features"]=torch.from_numpy(numeric)
        return base
    for idx in held[::max(1,len(held)//14)]:
        example(idx,idx,check=True)
    print("Inputs verified", len(held), flush=True)
    with torch.inference_mode():
        sizes=np.diff(data.offsets)
        hn=np.diff(data.history_offsets)
        blocks=[]
        arms=[]
        if not cross or fold is not None:
            arms += [(arm, index, index) for arm,index in zip(ARMS,(held,donors[held,0],donors[held,1]))]
        if cross or fold is not None:
            arms += [(arm,dh,du) for p,donor in enumerate(("a","b"))
                    for arm,dh,du in [(f"ownuser_{donor}history",donors[held,p],held),
                                      (f"{donor}user_ownhistory",held,donors[held,p])]]
        for arm,use,du in arms:
            order=np.lexsort((sizes[held],hn[use]//24))
            chunks=[]
            for left in range(0,len(order),32):
                b=order[left:left+32]
                samples=[data[int(i)] if arm=="own" else example(i,d,u) for i,d,u in zip(held[b],use[b],du[b])]
                pack={n:v.to(device) for n,v in collate_feeds(samples).items() if n!="target"}
                scores=model(pack)[~pack["candidate_padding"]].cpu().numpy()
                rows=np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in held[b]])
                chunks.append(pl.DataFrame({"row":rows,arm:scores}))
            frame=pl.concat(chunks).sort("row")
            blocks.append(frame[arm])
            print("Inferred",arm,len(frame),flush=True)
    flatidx=np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in np.sort(held)])
    out=data.keys[flatidx].with_columns(*blocks,pl.Series("target",data.targets[flatidx].numpy().astype(np.int8)))
    SCRATCH.mkdir(exist_ok=True)
    if limit:
        return
    fname=f"fold-{fold}.parquet" if fold is not None else ("cross.parquet" if cross else "scores.parquet")
    out.sort("feed_id","item_id").write_parquet(SCRATCH/fname)
    if not cross and fold is None:
        assess()


def assess():
    rows, _, _, incumbent, _, _, _ = reference()
    s=pl.read_parquet(SCRATCH/"scores.parquet")
    cols=["feed_id","item_id","target"]
    assert rows.select(cols).equals(s.select(cols).cast(rows.select(cols).schema))
    f=rows["feed_id"].to_numpy()
    ids=rows["item_id"].to_numpy()
    y=rows["target"].to_numpy()
    start=np.r_[0,1+np.flatnonzero(np.diff(f))]
    size=np.diff(np.r_[start,len(f)])
    mask=rows["tuning"].to_numpy()
    own,a,b=(s[c].to_numpy() for c in ARMS)
    # Let alpha=0 reproduce the incumbent ordering exactly in the own-logit scale.
    anchor=np.empty(len(f),float)
    for l,n in zip(start,size):
        block=slice(l,l+n)
        order=np.lexsort((ids[block], incumbent[block]))
        anchor[l+order]=np.sort(own[block]).astype(float) + np.arange(n)*1e-9
    def metrics(score):
        rank=ordinal(f,ids,score)
        return [float(per_feed_ndcg(f[m],y[m],rank[m])[1].mean()) for m in (mask,~mask)]
    baseline=metrics(incumbent)
    np.testing.assert_allclose(baseline,metrics(anchor),atol=1e-14)
    scores={name:metrics(v) for name,v in (("incumbent",incumbent),("own",own),("buyer_a",a),("buyer_b",b),("mean_donor",(a+b)/2))}
    weights=[-1,-.75,-.5,-.25,-.125,0.,.125,.25,.5,.75,1]
    results={}
    for name,delta in (("personal",own-(a+b)/2),("donor_difference",a-b)):
        grid=np.array([metrics(anchor+w*delta) for w in weights])
        picked=int(np.argmax(grid[:,0]))
        results[name]={"weight":weights[picked],"metrics":grid[picked].tolist(),
                       "delta":(grid[picked]-baseline).tolist(),
                       "early_grid":dict(zip(map(str,weights),grid[:,0].tolist()))}
    packet={"feeds":[int(mask[start].sum()),int((~mask[start]).sum())],"rows":len(rows),"raw_ndcg":scores,"weights":results,
            "own_minus_mean_of_two_donor_metrics":(np.array(scores["own"])-np.mean([scores["buyer_a"],scores["buyer_b"]],axis=0)).tolist()}
    (HERE/"results.json").write_text(json.dumps(packet,indent=2)+"\n")
    print(json.dumps(packet,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--assess",action="store_true")
    p.add_argument("--cross",action="store_true")
    p.add_argument("--fold",type=int,choices=(0,1,2))
    args=p.parse_args()
    assess() if args.assess else evaluate(args.device,args.limit,args.cross,args.fold)
