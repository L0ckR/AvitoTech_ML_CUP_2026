"""CPU verification on one complete real val shard and one complete real test shard."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from . import adapter as a
from .. import evaluate as ev
from .. import train
from ..adapt import loss


def user_audit():
    from ...item_pair_towers.data import ROSTER
    fit = np.load(a.prefix.WORK/"organic-fit.npy")
    feed = np.load(a.prefix.WORK/"organic-feed.npy")[fit]
    roster = pl.scan_parquet(ROSTER/"roster.parquet").filter(pl.col("feed_id").is_in(pl.Series(feed).implode()))
    roster = roster.select("feed_id","user_id","timestamp").collect()
    assert len(roster)==len(feed) and roster["user_id"].min()>0 and roster["user_id"].n_unique()==len(feed)
    out = {"fit_snapshots":len(roster), "fit_latest_timestamp":roster["timestamp"].max()}
    for split in ("val","test"):
        users = np.unique(np.concatenate([a.features.arr(split,k,"uid") for k in train.parts(split)]))
        overlap = np.intersect1d(users[users>0],roster["user_id"].to_numpy()).size
        start = min(int(a.features.arr(split,k,"timestamp").min()) for k in train.parts(split))
        assert overlap==0 and roster["timestamp"].max()<start
        out[split] = dict(known_buyers=int((users>0).sum()), fit_buyer_overlap=overlap,
                          first_timestamp=start, shards=len(train.parts(split)))
    return out


def parity(shard, matrix):
    stored = Path("/tmp/avito-prefix-item-choice-r02")
    read = lambda name: np.load(a.prefix.SUP/"val"/(name+".npy"),mmap_mode="r")
    feed, item, size = (read(k) for k in ("feed","item","size"))
    offset = np.r_[0,np.cumsum(size)]
    # The old feature archive sorts each feed by item, whereas native shards retain display order.
    where = np.searchsorted(feed,shard.feed)
    assert np.array_equal(feed[where],shard.feed)
    rows = np.concatenate([offset[j]+np.searchsorted(item[offset[j]:offset[j+1]],
                           shard.iid[shard.offset[k]:shard.offset[k+1]]) for k,j in enumerate(where)])
    np.testing.assert_array_equal(item[rows],shard.iid)
    candidate = np.load(a.prefix.WORK/"val-candidate.npy",mmap_mode="r")[rows]
    itarget = np.load(stored/"items-ordered.npy",mmap_mode="r")[candidate].astype("f4")
    state = np.load(stored/"states-ordered.npy",mmap_mode="r")[where]
    expected = np.einsum("ij,ij->i",np.repeat(state,shard.size,axis=0),itarget)
    visible = matrix[:,2]>0
    error = np.max(abs(expected[visible]-matrix[visible,0]))
    assert error<.001 and np.all(matrix[~visible]==0)
    return dict(keys_compared=len(rows),max_abs_vs_frozen_fp16_item_targets=float(error),
                correlation=float(np.corrcoef(expected[visible],matrix[visible,0])[0,1]))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(733)
    enc = a.TrajectoryEncoder("cpu")
    source = train.new_model().eval()
    train.restore_weights(source, "full-retrieval-muon42",64,"cpu")
    model = a.add_branch(source).eval()
    result = dict(user_isolation=user_audit(), frozen_model_sha=a.CHECKPOINT_SHA, frozen_book_sha=a.BOOK_SHA)
    for split in ("val","test"):
        s, block, lut = train.prepare(split,0,train.vectors(split),"cpu")
        extras = a.FineTuneInputs(block,enc)
        matrix = extras.trajectory.numpy()
        row = dict(feeds=len(s), candidate_keys=len(s.iid), with_preference=int(matrix[:,2].sum()),
                   finite=bool(np.isfinite(matrix).all()), cosine_range=[float(x) for x in (matrix[:,0].min(),matrix[:,0].max())])
        if split=="val":
            row.update(parity(s,matrix))
        ids = np.array([1,2,3,4])
        b = train.convert(block,ids,lut)
        full, graph, zero = (extras.attach(b,m) for m in ("full","graph","zero"))
        assert (full.finetune_extras[~b.candidate_mask]==0).all() and torch.equal(full.inputs,b.inputs)
        assert not graph.finetune_extras[...,-3:].any() and not zero.finetune_extras.any()
        assert torch.equal(full.finetune_extras[...,:10],graph.finetune_extras[...,:10])
        with torch.no_grad():
            mask=b.candidate_mask
            ref=source(b)[mask]
            for arm in (full,graph,zero):
                assert torch.equal(model(arm)[mask],ref)
        row["zero_initialized_3_arms_bitwise_source_scores"]=True
        if split=="val":
            # Exercise the published location of the new MLP on labels from the fit wave only.
            with np.load(ev.DATA) as prior:
                fit_ids=prior["f"][prior["off"][:-1]][prior["fit"]]
            chosen=np.flatnonzero(np.isin(s.feed,fit_ids))[:4]
            assert len(chosen)==4
            bx=extras.attach(train.convert(block,chosen,lut))
            a.trainable_top_and_extras(model)
            loss(model,bx,"cpu").backward()
            grad=model.finetune_mlp[2].weight.grad
            assert grad.isfinite().all() and grad.abs().sum()>0
            row["final_mlp_layer_gradient_l1"]=float(grad.abs().sum())
            model.eval()
        result[split] = row
    ev.write_report(Path(__file__).with_name("proof.json"),result)
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
