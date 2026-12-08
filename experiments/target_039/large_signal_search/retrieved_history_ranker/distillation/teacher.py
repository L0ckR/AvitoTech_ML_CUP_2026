"""Export averaged logits of three owned production r02 teachers, in raw occurrence order.

Default CLI action checks two complete original menus on CPU and writes only
a JSON diagnostic. Opt-in export writes one float32 vector per source shard.
"""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from features import candidate_features
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from ...bracketed_choices.native import CACHE as PRIOR_CACHE, PRIOR, PRIOR_SHARDS, RAW_TRAIN
from ...sequential_transducer.data import Shard, vectors
from ...sequential_transducer.stage import inventory
from experiments.neural_fulltrain_20261117.compare import digest as sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
CHECKPOINTS = ROOT/"solution/history-neural-fulltrain-r02"
ARCHIVE = HERE.parents[1]/"cross_source_stack/strong.json"
OUT = Path("/tmp/avito-retrieved-history-ranker/teacher-r02")
TRANSFER_FIELDS = ("candidate_embeddings","candidate_features","candidate_category","candidate_padding",
                   "history_embeddings","history_category","history_type","history_source","history_padding","user_embedding")


def load_models(device):
    records = json.loads(ARCHIVE.read_text())["r02"]
    models, hashes = [], {}
    first = None
    for seed in (42,666,2026):
        path = CHECKPOINTS/f"seed-{seed}"/"pretrained.pt"
        h = sha(path)
        if h != records[str(seed)]["checkpoint_sha256"]:
            raise ValueError(f"Unexpected source-only r02 checkpoint for seed {seed}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["epoch"] != 0 or set(state["feature_names"]) & {"pos","position","target","time","feed_id","user_id"}:
            raise ValueError("Teacher must use the native production-only checkpoint and causal content fields")
        if first is None:
            first = state
        for k in ("feature_names","normalization","model_params"):
            if first[k] != state[k]:
                raise ValueError(f"Teachers require different {k}")
        model = HistoryRanker(**state["model_params"])
        model.load_state_dict(state["state_dict"], strict=True)
        models.append(model.to(device).eval())
        hashes[str(seed)] = h
    return models, first, hashes


def r02_inputs(path, part, spec, bank):
    numeric = candidate_features(path, bank)
    prior = PRIOR_CACHE/f"prior-except-{part}.parquet" if part in PRIOR_SHARDS else PRIOR
    keep = numeric["item_id"].unique().implode()
    table = pl.scan_parquet(prior).filter(pl.col("item_id").is_in(keep)).collect()
    dataset = FeedData(RAW_TRAIN, history_limit=spec["model_params"]["history_limit"], files=[path],
                       features=numeric, feature_names=spec["feature_names"], prior_table=table)
    dataset.set_normalization(spec["normalization"])
    return dataset, prior


@torch.inference_mode()
def predict(models, batch, device):
    # Allowlist prevents any exposure of the production order and response to the forward path.
    x = {k:batch[k].to(device) for k in TRANSFER_FIELDS}
    return torch.stack([m(x).float() for m in models]).mean(0).masked_fill(x["candidate_padding"],0.)


def probabilities(logits, padding):
    if torch.any(padding.all(1)):
        raise ValueError("An entire training menu is padding")
    return logits.float().masked_fill(padding,-torch.inf).softmax(1)


def gather_logits(flat, offsets, local_ids, device):
    """Read one student's complete batch from a shard's native-position teacher cache."""
    ids = np.asarray(local_ids, dtype=np.int64)
    if ids.ndim != 1 or not len(ids) or ids.min() < 0 or ids.max() >= len(offsets)-1:
        raise ValueError("Invalid local feed indices")
    n = offsets[ids+1]-offsets[ids]
    if np.any(n <= 0) or len(flat) != offsets[-1]:
        raise ValueError("Teacher cache and native shard offsets differ")
    position = np.arange(n.max())[None, :]
    padding = position >= n[:,None]
    row = offsets[ids,None]+np.minimum(position,n[:,None]-1)
    values = np.asarray(flat[row],dtype="f4")
    values[padding] = 0
    return torch.from_numpy(values).to(device), torch.from_numpy(padding).to(device)


def distilled_loss(student, teacher, clicks, padding):
    """One loss per menu. Averages are over feeds with at least one observed positive."""
    p = clicks.float().masked_fill(padding, 0)
    num = p.sum(1,keepdim=True)
    soft = probabilities(teacher.detach(), padding)
    target = .5*(p/num.clamp_min(1) + soft)
    log_p = student.float().masked_fill(padding,-torch.inf).log_softmax(1).masked_fill(padding,0)
    losses = -(target*log_p).sum(1)
    return losses[num[:,0]>0].mean() if (num>0).any() else student.sum()*0.


def align(dataset, shard):
    # feed_id and the original candidate slot identify repeat exhibitions of the
    # same listing. Logged position verifies alignment but is excluded from logits.
    order = np.argsort(shard.feed)
    feed = dataset.feeds["feed_id"].to_numpy()
    which = order[np.searchsorted(shard.feed[order],feed)]
    np.testing.assert_array_equal(shard.feed[which],feed)
    np.testing.assert_array_equal(shard.size[which],np.diff(dataset.offsets))
    ids = dataset.keys["item_id"].to_numpy()
    original = np.concatenate([np.arange(shard.offset[g],shard.offset[g+1]) for g in which])
    np.testing.assert_array_equal(shard.iid[original],ids)
    np.testing.assert_array_equal(shard.pos[original],dataset.positions.numpy())
    return which, original


def proof(models, spec, hashes, part, paths, bank):
    shard = Shard("train",part)
    sizes = shard.size
    groups = [int(np.flatnonzero((sizes>=17)&(sizes<=32))[0]), int(np.flatnonzero((sizes>=65)&(sizes<=96))[0])]
    feeds = shard.feed[groups]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"two-real-menus.parquet"
        raw = pl.scan_parquet(paths[part]).filter(pl.col("feed_id").is_in(pl.Series(feeds).implode())).drop("target").collect()
        raw.write_parquet(path)
        data, prior = r02_inputs(path,part,spec,bank)
        which, original = align(data,shard)
        batch = collate_feeds([data[n] for n in range(len(data))])
    mask = batch["candidate_padding"]
    started = time.perf_counter()
    logits = predict(models,batch,"cpu")
    elapsed = time.perf_counter()-started
    q = probabilities(logits,mask)
    assert torch.count_nonzero(q[mask]).item() == 0
    torch.testing.assert_close(q.sum(1),torch.ones(len(q)),atol=2e-7,rtol=0)
    reverse = torch.arange(mask.shape[1]-1,-1,-1)
    reordered = {k:(v[:,reverse] if k.startswith("candidate_") else v) for k,v in batch.items()}
    swapped = predict(models,reordered,"cpu")
    permutation_error = (swapped[:,reverse]-logits).abs()[~mask].max().item()
    torch.testing.assert_close(swapped[:,reverse][~mask], logits[~mask], atol=4e-5,rtol=0)
    # Alter all logged position and outcome inputs, and independently remove both.
    perturbed = {**batch,"target":torch.ones_like(mask),"position":torch.zeros_like(batch["position"])}
    torch.testing.assert_close(predict(models,perturbed,"cpu"),logits,atol=0,rtol=0)
    clean = {k:v for k,v in batch.items() if k in TRANSFER_FIELDS}
    torch.testing.assert_close(predict(models,clean,"cpu"),logits,atol=0,rtol=0)
    for j in range(len(data)):
        one = collate_feeds([data[j]])
        z = predict(models,one,"cpu")[0]
        torch.testing.assert_close(logits[j][~mask[j]], z, atol=4e-5,rtol=0)
    # Exercise the exact streaming reader without writing a full 500k-row shard.
    local = np.argsort(which)
    slates = [logits[k][~mask[k]].numpy() for k in local]
    tiny_off = np.r_[0,np.cumsum([len(s) for s in slates])]
    reread, remask = gather_logits(np.concatenate(slates),tiny_off,np.argsort(local),"cpu")
    torch.testing.assert_close(reread,logits,atol=0,rtol=0)
    torch.testing.assert_close(remask,mask,atol=0,rtol=0)
    y = torch.zeros_like(logits)
    y[~mask] = torch.from_numpy(shard.target[original].astype("f4"))
    student = torch.linspace(-.2,.3,mask.numel()).reshape(mask.shape).requires_grad_()
    teacher = logits.clone().requires_grad_()
    objective = distilled_loss(student,teacher,y,mask)
    objective.backward()
    target = .5*(y/y.sum(1,keepdim=True)+q)
    expected = (probabilities(student.detach(),mask)-target)/len(which)
    torch.testing.assert_close(student.grad, expected, atol=6e-8,rtol=0)
    assert teacher.grad is None and torch.count_nonzero(student.grad[mask]).item()==0
    result = dict(part=part,feed_id=shard.feed[which].tolist(),rows=len(original),sizes=shard.size[which].tolist(),
                  positives=y.sum(1).tolist(),padded_slots=int(mask.sum()),true_target_was_removed_from_raw=True,
                  reported_pos_used_for_occurrence_alignment_only=True, removing_or_mutating_position_target_logit_error=0.,
                  candidate_permutation_max_logit_error=permutation_error,
                  teacher_pad_probability=0.,row_probability_sums=q.sum(1).tolist(),kd_loss=objective.item(),
                  kd_gradient_max_error=(student.grad-expected).abs().max().item(),standard_cpu_three_forwards_seconds=elapsed,
                  mean_logits_checkpoints=hashes,prior=str(prior),raw_occurrence_alignment=True,
                  native_shard_reader_bitwise_roundtrip=True)
    (HERE/"proof.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def export_part(models,spec,hashes,part,paths,bank,args):
    path = OUT/f"{part:03d}.npy"
    manifest = path.with_suffix(".json")
    shard = Shard("train",part)
    keys = {n:sha(shard.path/(n+".npy")) for n in ("feed","offset","iid","pos")}
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["checkpoint_sha256"]!=hashes or old["key_sha256"]!=keys or sha(path)!=old["logit_sha256"]:
            raise ValueError(f"Existing teacher shard {part} differs")
        return
    begin = time.perf_counter()
    dataset, prior = r02_inputs(paths[part],part,spec,bank)
    which, original = align(dataset,shard)
    if len(which)!=len(shard.feed) or np.unique(which).size!=len(which):
        raise ValueError("Export requires all complete source feeds")
    result = np.full(len(original),np.nan,"f4")
    order = np.argsort(np.diff(dataset.offsets)+np.diff(dataset.history_offsets),kind="stable")
    for start in range(0,len(order),args.batch_size):
        subset = order[start:start+args.batch_size]
        batch = collate_feeds([dataset[n] for n in subset])
        logits = predict(models,batch,args.device)
        local = np.concatenate([np.arange(dataset.offsets[n],dataset.offsets[n+1]) for n in subset])
        result[original[local]] = logits.cpu()[~batch["candidate_padding"]].numpy()
    if not np.isfinite(result).all():
        raise ValueError("Incomplete or nonfinite teacher logit file")
    OUT.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as tmp:
        np.save(tmp,result)
    Path(tmp.name).replace(path)
    doc = dict(shard=part,feeds=len(which),rows=len(result),seconds=time.perf_counter()-begin,
               occurrence_order="native Shard.offset from /tmp/avito-sequential-transducer/train",prior=str(prior),
               prior_sha256=sha(prior),checkpoint_sha256=hashes,logit_sha256=sha(path),key_sha256=keys)
    with tempfile.NamedTemporaryFile(mode="w",dir=OUT,delete=False) as tmp:
        json.dump(doc,tmp,indent=2)
    Path(tmp.name).replace(manifest)
    print("teacher export",part,doc["rows"],round(doc["seconds"],2),flush=True)


def main(args):
    if not args.export and args.device!="cpu":
        raise ValueError("The small proof runs on CPU")
    if not 0<=args.first<=args.last<512 or args.batch_size<1:
        raise ValueError("Invalid source range or batch size")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    models,spec,hashes=load_models(args.device)
    paths=inventory("train")
    bank=vectors("train")
    if args.export:
        for part in range(args.first,args.last+1):
            export_part(models,spec,hashes,part,paths,bank,args)
    else:
        proof(models,spec,hashes,args.first,paths,bank)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    cli.add_argument("--first",type=int,default=0)
    cli.add_argument("--last",type=int,default=511)
    cli.add_argument("--batch-size",type=int,default=24)
    cli.add_argument("--export",action="store_true")
    main(cli.parse_args())
