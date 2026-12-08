"""Score unchanged official menus, select on the nested early proxy, evaluate both later waves."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from . import data, fit
from .. import evaluate as ev, seed_pool, train
from ..transfer_audit import chronological
from ..v9_stream.complement16 import against_swa
from ..weight_average import after_fullft, evaluate as average, forecast


GRID = (0.,1/32,1/16,1/8,1/4)


def gather(vectors, idx):
    values = np.zeros((*idx.shape,128),dtype="i1")
    mask = idx>=0
    values[mask] = vectors[idx[mask]]
    return fit.tensor(values)


@torch.inference_mode()
def predict(model, split, keys, groups):
    shards = [train.Shard(split,p) for p in train.parts(split)]
    bank = train.vectors(split)
    queries, lengths = [], []
    for shard in shards:
        length = np.minimum(shard.hlen.astype("i4"),data.WIDTH)
        locus = length[:,None]-1-np.arange(data.WIDTH)
        rows = np.arange(len(shard))[:,None]
        def ordered(values, default):
            return np.where(locus>=0,values[rows,np.maximum(locus,0)],default)
        idx = ordered(shard.hidx,-1)
        meta = np.stack([ordered(getattr(shard,key),0) for key in ("hcat","htype","hsource")],axis=-1)
        for lo in range(0,len(shard),96):
            ix = slice(lo,lo+96)
            q = fit.query(model,gather(bank,idx[ix]),fit.tensor(meta[ix]),fit.tensor(length[ix]))
            queries.append(q["fe"].numpy())
        lengths.append(length)
    all_query = np.concatenate(queries)
    all_length = np.concatenate(lengths)
    feed = np.concatenate([s.feed for s in shards])
    buyer = np.concatenate([s.uid for s in shards])
    groups_native = groups[np.argsort(np.argsort(feed))]
    donor = np.empty(len(feed),"i8")
    for group in np.unique(groups_native):
        ids = np.flatnonzero(groups_native==group)
        donor[ids] = ids[fit.matched_queries(all_length[ids],buyer[ids])]
    if np.any(groups_native[donor]!=groups_native) or len(np.unique(donor))!=len(feed):
        raise ValueError("History control crosses evaluation cohorts or sample is incomplete")
    frames = []
    start = 0
    for shard in shards:
        ix = np.arange(start,start+len(shard))
        candidate_q = np.repeat(ix,shard.size)
        chunks = []
        for lo in range(0,len(shard.iid),4096):
            sl = slice(lo,lo+4096)
            v = model.out_vec(fit.item_rep(model,gather(bank,shard.idx[sl]),fit.tensor(shard.cat[sl].copy()))).numpy()
            b = candidate_q[sl]
            chunks.append(np.stack([np.einsum("ij,ij->i",all_query[j],v) for j in (b,donor[b])],axis=1))
        a = np.concatenate(chunks)
        frames.append(pl.DataFrame(dict(feed_id=feed[candidate_q],item_id=shard.iid,actual=a[:,0],swapped=a[:,1])))
        start+=len(shard)
    frame=pl.concat(frames).sort(ev.KEY)
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys) or not np.isfinite(frame.select("actual","swapped").to_numpy()).all():
        raise ValueError("Invalid exposure coverage or scores")
    return frame


def mixing(base, feature, off, weight):
    return ev.mixture(base,feature,ev.standardized(base,off),ev.standardized(feature,off),weight)


def paired(candidate, base, label):
    comparison = ev.compare(candidate,base,label)
    return {k:comparison[k] for k in ("delta","top1_helped","top1_hurt","feeds_helped","feeds_hurt")}


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    weights = data.WORK/"content-encoder.pt"
    proof = json.loads((data.HERE/"fit.json").read_text())
    if ev.sha(weights)!=proof["weights_sha"] or proof["data_sha"]!=ev.sha(data.HERE/"data.json"):
        raise ValueError("Training inputs or weights changed")
    model = fit.network().eval()
    model.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"),strict=True)
    card, incumbent = against_swa.issued()
    keys, off = seed_pool.canonical("val")
    with np.load(ev.DATA) as archive:
        d = dict(archive)
    groups = np.select([d[w] for w in ("cal","early","late")],[1,2,3],default=0)
    signal = predict(model,"val",keys,groups)
    val_path = data.WORK/"val.parquet"
    signal.write_parquet(val_path)
    actual, swap = [signal[name].to_numpy() for name in ("actual","swapped")]
    raw = after_fullft.read_forecasts(forecast.forecast_path("val",512),keys,card["validation_sha"])
    neural = average.raw_model(raw,"mean","pool",off)
    judge = ev.official_scorer()
    kc,yc,oc,parents = chronological.calibration_data()
    cal = np.repeat(d["cal"],np.diff(off))
    if not keys.filter(pl.Series(cal)).cast(kc.schema).equals(kc):
        raise ValueError("Wrong calibration keys")
    inner = after_fullft.half(parents["chronological_refit"],neural[cal],oc)
    curve = []
    for w in GRID:
        score = mixing(inner,actual[cal],oc,w)
        stats = ev.assess(score,kc["feed_id"].to_numpy(),kc["item_id"].to_numpy(),yc,judge)
        curve.append(stats["summary"]["ndcg"])
    np.testing.assert_allclose(curve[0],.3744081237623924,rtol=0,atol=1e-12)
    weight = GRID[int(np.argmax(curve))]
    selection = dict(weight=weight,grid=GRID,ndcg=curve,fit_sha=ev.sha(data.HERE/"fit.json"),
                     feature_sha=ev.sha(val_path),calibration_size=len(oc)-1,proxy_sha=ev.sha(chronological.SCORES))
    ev.write_report(data.HERE/"selection.json",selection)
    old = ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    base = after_fullft.half(old,neural,off)
    waves = {}
    for wave in ("early","late"):
        keep=np.repeat(d[wave],np.diff(off))
        ground=[d[name][keep] for name in ("f","i","y")]
        ref=ev.assess(base[keep],*ground,judge)
        np.testing.assert_allclose(ref["summary"]["ndcg"],card["waves"][wave]["ndcg"]["mean"],rtol=0,atol=1e-12)
        stats = {}
        for name,w in (("selected",weight),("fixed_1_16",1/16),("standalone",1.)):
            real,sham = [ev.assess(mixing(base,x,off,w)[keep],*ground,judge) for x in (actual,swap)]
            stats[name] = dict(ndcg=real["summary"]["ndcg"],swapped=sham["summary"]["ndcg"],
                               vs_swa=paired(real,ref,ground[-1]),vs_swapped=paired(real,sham,ground[-1]))
        waves[wave] = dict(feeds=int(d[wave].sum()),swa512=ref["summary"]["ndcg"],**stats)
    eligible = all(v["selected"][c]["delta"]>0 for v in waves.values() for c in ("vs_swa","vs_swapped"))
    result = dict(waves=waves,eligible=eligible,weight=weight,selection_sha=ev.sha(data.HERE/"selection.json"),
                  public=None,incumbent_sha=ev.sha(incumbent))
    ev.write_report(data.HERE/"validation.json",result)
    print(json.dumps(result,indent=2),flush=True)
    if eligible:
        test_keys,test_off=seed_pool.canonical("test")
        feature=predict(model,"test",test_keys,np.zeros(len(test_off)-1,dtype="i1"))["actual"].to_numpy()
        scores=mixing(ev.keyed_scores(incumbent,test_keys),feature,test_off,weight)
        out=data.HERE/"submission-history-feed-open-swa512.parquet"
        with TemporaryDirectory(dir=data.HERE) as tmp:
            path=Path(tmp)/"test.parquet"
            ev.write_submission(test_keys.with_columns(pl.Series("score",scores)),ev.TEMPLATE,path)
            template,restored = map(pl.read_parquet,(ev.TEMPLATE,path))
            if template.schema!=restored.schema or not template.select(ev.KEY).equals(restored.select(ev.KEY)):
                raise ValueError("Test keys differ from official template")
            np.testing.assert_array_equal(ev.keyed_scores(path,test_keys).view("u4"),scores.view("u4"))
            os.replace(path,out)
        ev.write_report(data.HERE/"submission.json",dict(path=str(out),sha256=ev.sha(out),rows=len(test_keys),
                        feeds=len(test_off)-1,public=None,validation_sha=ev.sha(data.HERE/"validation.json")))


if __name__ == "__main__":
    main()
