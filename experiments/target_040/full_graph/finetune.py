"""Fine-tune a wide graph checkpoint on the earlier random-order day with source-only co-visits."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.data.loader import SplitTensors
from avito_ranker.features.names import EXPOSURE_INPUT, FEED_CONTEXT_INPUTS
from avito_ranker.features.exposure import cap_and_log
from avito_ranker.model import Checkpoint, RankerConfig, build_ranker
from avito_ranker.training import finetune as upstream

from evaluate import write_submission
from neural_prepare import write_json
from experiments.target_039.large_signal_search.retrieved_history_ranker import inputs
from experiments.target_039.large_signal_search.retrieved_history_ranker.grouped_adaptation.dataset import Split, Slates
from experiments.target_039.large_signal_search.retrieved_history_ranker.history import compact_block
from experiments.target_039.large_signal_search.sequential_transducer.batches import GPUBlock
from .. import raw_shards, validation
from ..donors import DonorIndex, NAMES as GRAPH_NAMES
from ..reference_inputs import adapter_features, exposure, prior_audience
from ..reference_inputs.blocks import NAMES, Source, order
from ..reference_inputs.sequence import OUT as SEQUENCE
from ..swing.measure import ndcg, offsets
from ..trajectory import adapter as trajectory
from ..warm_adaptation.run import within_feed
from . import pool, swap_loss
from .train import atomic_save


EXTRA = [*FEED_CONTEXT_INPUTS, "seq_inv20", "seq_exposure", "seq_norm", "r02", "train_frequency", "train_response"]


def extra_names(args):
    names = list(EXTRA)
    if getattr(args,"expanded",False):
        names.extend(adapter_features.NAMES)
    if getattr(args,"encoder_dir",None):
        names.extend([*trajectory.PRIOR,*trajectory.PERSONAL])
    return names


def report_path(args):
    suffix = "" if args.source.name == "graph192-601" else "-" + args.source.name
    return Path(__file__).with_name(args.run.name + suffix + ".json")


def seed_suffix(seed):
    return "" if seed == 3407 else f"-seed{seed}"


class EvaluationSplit(Split):
    def __init__(self, split, args):
        self.device, self.which = torch.device(args.device),split
        self._planner = SplitTensors.plan_batches
        files = sorted((args.raw/split/"impressions").glob("part-*.parquet"))
        if len(files)!=64:
            raise ValueError("Incomplete evaluation split")
        native = [raw_shards.load_shard(args.raw,split,p) for p in files]
        fields = (*GPUBlock.histories,*GPUBlock.candidates,"user","size","hlen","x","rank2","uid","feed","iid","timestamp")
        self.slates = Slates(**{n:np.concatenate([getattr(s,n) for s in native]) for n in fields})
        self.feed_sizes = self.slates.size.astype("i8")
        self.user_ids = self.slates.uid
        self.slates.offset = np.r_[0,self.feed_sizes.cumsum()]
        self.feeds_by_part = {}
        start = 0
        for shard in native:
            self.feeds_by_part[shard.part] = shard,start
            if not np.array_equal(shard.offset,self.slates.offset[start:start+len(shard)+1]-self.slates.offset[start]):
                raise ValueError("Invalid raw candidate offsets")
            start += len(shard)
        self.block,self.bank = compact_block(self.slates,raw_shards.vectors(args.raw,split),args.device)
        donors = DonorIndex()
        graph = np.concatenate([donors.for_shard(s) for s in native])
        cfg = json.loads((args.source/"config.json").read_text())
        cols = [c["file"] for c in cfg["model"]["view"]["inputs"]]
        if cols[:len(inputs.NAMES)] != list(inputs.NAMES):
            raise ValueError("Source dense features cannot be reproduced on this split")
        extra_cols = cols[len(inputs.NAMES):]
        arrays = {}
        if EXPOSURE_INPUT in extra_cols:
            a = exposure.OUT/(split+".npy")
            record = json.loads((exposure.OUT/"receipt.json").read_text())
            if pool.digest(a) != record["sha256"][split] or cfg["exposure_sha"] != pool.digest(exposure.OUT/"receipt.json"):
                raise ValueError("Light input no longer matches the source")
            arrays[EXPOSURE_INPUT] = cap_and_log(np.load(a,mmap_mode="r"))
        if "audience_sha" in cfg:
            a = prior_audience.OUT/(split+".npy")
            record = json.loads((prior_audience.OUT/"receipt.json").read_text())
            if pool.digest(a) != record["files"][split] or cfg["audience_sha"] != pool.digest(prior_audience.OUT/"receipt.json"):
                raise ValueError("Typed inputs no longer match the source")
            audience = np.load(a,mmap_mode="r")
            for k,name in enumerate(prior_audience.NAMES):
                arrays[name] = np.zeros(len(audience),"f4") if cfg["mask_audience"] else np.log1p(audience[:,k].astype("f4"))
        src = Source(split)
        pieces = []
        context = [NAMES.index(n) for n in FEED_CONTEXT_INPUTS]
        for part in order(len(src.n),split):
            fr, cr, _ = src.ranges(part)
            with np.load(src.cache(int(part)),allow_pickle=False) as stored:
                dense = stored["features"][:,context]
            seq = np.log1p(np.load(SEQUENCE/split/f"{part:04d}.npy",allow_pickle=False))
            table = pl.DataFrame({"feed_id":np.repeat(src.feeds["feed_id"].to_numpy()[fr],src.n[fr]),
                                  "item_id":src.values("cand_item_id",cr)})
            pieces.append(table.with_columns(*[pl.Series(n,dense[:,i].astype("f4")) for i,n in enumerate(FEED_CONTEXT_INPUTS)],
                                             *[pl.Series(n,seq[:,i]) for i,n in enumerate(EXTRA[len(context):len(context)+3])],
                                             *[pl.Series(n,a[cr]) for n,a in arrays.items()]))
        keys = self.keys().join(pl.concat(pieces),on=pool.KEYS,how="left",validate="1:1",maintain_order="left")
        if extra_cols != list(GRAPH_NAMES):
            values = []
            for col in extra_cols:
                values.append(graph[:,GRAPH_NAMES.index(col)] if col in GRAPH_NAMES else keys[col].to_numpy())
            graph = np.column_stack(values).clip(-10,10).astype("f2")
        self.graph = torch.as_tensor(graph,device=self.device)
        self.r02_path = args.r02_dir/f"r02-{split}.parquet"
        keys = pool.join_exact(keys,self.r02_path,"score","r02")
        keys = keys.join(pl.read_parquet(args.items),on="item_id",how="left",validate="m:1",maintain_order="left")
        keys = keys.with_columns(pl.col("shown").cast(pl.Float64).log1p().alias("train_frequency"),
                                 (pl.col("hits").cast(pl.Float64).log1p()-pl.col("expected_position").log1p()).alias("train_response"))
        self.extra_names = extra_names(args)
        if getattr(args,"expanded",False):
            p = adapter_features.OUT/(split+".parquet")
            manifest = adapter_features.OUT/"receipt.json"
            if pool.digest(p) != json.loads(manifest.read_text())["splits"][split]["sha256"]:
                raise ValueError("Additional fine-tune inputs differ from their receipt")
            self.expanded_sha = pool.digest(manifest)
            keys = keys.join(pl.read_parquet(p),on=pool.KEYS,how="left",validate="1:1",maintain_order="left")
        if getattr(args, "encoder_dir", None):
            encoded, self.encoder_sha = trajectory.read(args.encoder_dir, split)
            keys = keys.join(encoded, on=pool.KEYS, how="left", validate="1:1", maintain_order="left")
        self.extra_values = keys.select(self.extra_names).to_numpy(order="c").astype("f4")
        if not np.isfinite(self.extra_values).all() or len(self.extra_values)!=len(self.slates.iid):
            raise ValueError("Missing fine-tune values")
        self.finetune_extras = None


def source(args):
    config = json.loads((args.source/"config.json").read_text())
    if config.get("encoder") == "gru":
        raise ValueError("The upstream fine-tune builds attention rankers")
    name = args.source/f"mean-{args.step}.pt"
    receipt = json.loads((args.source/f"mean-{args.step}-val.json").read_text())
    signature = pool.digest(name)
    if signature!=receipt["model_sha256"]:
        raise ValueError("Graph weights disagree with their validation receipt")
    state = torch.load(name,map_location="cpu",weights_only=True)
    return Checkpoint(RankerConfig.from_dict(config["model"]),state["model"]),signature


def indices(data,args):
    ts, users = data.slates.timestamp, data.user_ids
    later = ts>validation.FIT_END
    test_users = pl.scan_parquet(sorted((args.raw/"test/impressions").glob("part-*.parquet"))).select(
        "user_id").unique().collect()["user_id"].to_numpy()
    banned = np.unique(np.r_[users[later],test_users])
    fit = ~later & ~np.isin(users,banned[banned>0])
    if later.sum()!=6880 or not fit.any():
        raise ValueError("Wrong agreement roster")
    return data.time_order(np.flatnonzero(fit)),data.time_order(np.flatnonzero(later))


def restore_model(checkpoint, state, args):
    model = build_ranker(checkpoint,n_finetune_extras=len(extra_names(args))).to(args.device)
    model.use_validation_domain()
    model.load_state_dict(state,strict=True)
    return model


def train(args):
    checkpoint, source_sha = source(args)
    data = EvaluationSplit("val",args)
    fit, hold = indices(data,args)
    mean,std = data.scaler(fit)
    data.apply_scaler(mean,std)
    recipe = upstream.load_finetune_recipe()
    proof = dict(source_sha=source_sha,step=args.step,fit_feeds=len(fit),external_feeds=len(hold),
                 fit_feed_sha=hashlib.sha256(np.sort(data.slates.feed[fit]).astype("<i4").tobytes()).hexdigest(),
                 inputs=data.extra_names, scale_sha=hashlib.sha256(mean.tobytes()+std.tobytes()).hexdigest(),
                 items_sha=pool.digest(args.items), source_r02_sha=pool.digest(data.r02_path),
                 upstream_sha=pool.digest(Path(upstream.__file__)), recipe=vars(recipe),seed=args.seed,device=args.device)
    if args.expanded:
        proof["expanded_sha"] = data.expanded_sha
    if getattr(args, "encoder_dir", None):
        proof.update(encoder_sha=data.encoder_sha, encoder_val_sha=pool.digest(args.encoder_dir / "val.parquet"))
    if args.swap_loss:
        proof["swap_loss_sha"]=pool.digest(Path(swap_loss.__file__))
    path = args.run/"adapted.pt"
    if not path.exists():
        print("fitting",args.step,len(fit),len(hold),flush=True)
        with swap_loss.objective(args.swap_loss):
            adapted = upstream.train_fold_model(checkpoint,data,fit,args.seed,recipe)
        atomic_save(path,dict(proof=proof,model=adapted.state_dict(),mean=mean.tolist(),std=std.tolist()))
        del adapted
    saved = torch.load(path,map_location="cpu",weights_only=True)
    if saved["proof"]!=proof:
        raise ValueError("Different trained weights or normalization")
    adapted = restore_model(checkpoint,saved["model"],args)
    original = build_ranker(checkpoint).to(args.device)
    result = data.predict(adapted,hold).rename({"score":"adapted"}).join(
        data.predict(original,hold).rename({"score":"original"}),on=pool.KEYS,how="inner",validate="1:1")
    rawlabels = validation.read_labels(args.raw)
    meta = pl.DataFrame({"feed_id":data.slates.feed,"user_id":data.user_ids})
    result = result.join(rawlabels,on=pool.KEYS,how="left",validate="1:1").join(meta,on="feed_id",validate="m:1").sort(pool.KEYS)
    r02 = pl.read_parquet(data.r02_path).rename({"score":"r02"})
    result = result.join(r02,on=pool.KEYS,how="left",validate="1:1",maintain_order="left")
    if result.null_count().to_numpy().any() or len(result)!=sum(validation.EXPECTED[w][1] for w in ("early","late")):
        raise ValueError("Missing complete held-out ranking keys")
    f,y,t,u = [result[k].to_numpy() for k in ("feed_id","target","timestamp","user_id")]
    start,m = offsets(f)
    original_z,adapted_z = [within_feed(result[k].to_numpy(),np.r_[start,len(f)]) for k in ("original","adapted")]
    scores = {k:result[k].to_numpy() for k in ("original","adapted")}
    scores["half_adapted"] = .5*(original_z+adapted_z)
    scores["half_adapted_with_r02"] = .7*within_feed(scores["half_adapted"],np.r_[start,len(f)])+.3*result["r02"].to_numpy()
    values = {k:ndcg(f,y,v) for k,v in scores.items()}
    if args.swap_loss:
        control=args.run.with_name(args.run.name.removesuffix("-swap"))
        previous=json.loads((control/"validation.json").read_text())
        if ({k:v for k,v in proof.items() if k!="swap_loss_sha"}!=previous["training"] or
                pool.digest(control/"held.parquet")!=previous["held_sha"]):
            raise ValueError("Temporal loss control differs in features, buyers, seed or schedule")
        baseline=pool.join_exact(result.select(pool.KEYS),control/"held.parquet","adapted","control")
        values["control_adapted"]=ndcg(f,y,baseline["control"].to_numpy())
    values["issued_swa512"] = pl.DataFrame({"feed_id":f[start]}).join(
        pl.read_parquet(validation.ARCHIVE,columns=["feed_id","issued_swa512"]),on="feed_id",how="left",
        validate="1:1",maintain_order="left")["issued_swa512"].to_numpy()
    waves = {}
    for name,take in (("early",t[start]<=validation.TUNE_END),("late",t[start]>validation.TUNE_END)):
        if not np.isfinite(values["issued_swa512"][take]).all() or int(take.sum())!=validation.EXPECTED[name][0]:
            raise ValueError("Missing native held baseline")
        pairs = (("adapted","original"),("half_adapted","original"),("half_adapted_with_r02","issued_swa512"))
        if args.swap_loss:
            pairs+=(("adapted","control_adapted"),)
        waves[name] = dict(feeds=int(take.sum()),ndcg={a:float(v[take].mean()) for a,v in values.items()},
                           paired={a+"_minus_"+b:pool.pair(values[a][take],values[b][take],u[start][take],f[start][take])
                                   for a,b in pairs})
    out = args.run/"held.parquet"
    result.select(pool.KEYS).with_columns(*[pl.Series(k,v) for k,v in scores.items()]).write_parquet(out)
    report = dict(training=proof,waves=waves,adapted_sha=pool.digest(path),held_sha=pool.digest(out))
    write_json(args.run/"validation.json",report)
    write_json(report_path(args),report)
    print({w:r["ndcg"] for w,r in waves.items()},flush=True)


def test(args):
    checkpoint,source_sha = source(args)
    path = args.run/"adapted.pt"
    saved = torch.load(path,map_location="cpu",weights_only=True)
    fit = json.loads((args.run/"validation.json").read_text())
    if fit["adapted_sha"]!=pool.digest(path) or source_sha!=fit["training"]["source_sha"]:
        raise ValueError("Test checkpoint differs from its validation counterpart")
    pool.verify_r02_test(args.r02_dir/"r02-test.parquet", fit["training"]["source_r02_sha"])
    if pool.digest(args.items)!=fit["training"]["items_sha"]:
        raise ValueError("Item table differs from the chronological fine-tune")
    data = EvaluationSplit("test",args)
    if args.expanded and data.expanded_sha != fit["training"]["expanded_sha"]:
        raise ValueError("Additional columns changed between fine-tuning and test")
    if getattr(args, "encoder_dir", None) and (data.encoder_sha != fit["training"]["encoder_sha"] or
            pool.digest(args.encoder_dir / "val.parquet") != fit["training"]["encoder_val_sha"]):
        raise ValueError("Frozen history encoder differs from fine-tuning")
    data.apply_scaler(np.asarray(saved["mean"],"f4"),np.asarray(saved["std"],"f4"))
    a = data.predict(restore_model(checkpoint,saved["model"],args))
    b = data.predict(build_ranker(checkpoint).to(args.device))
    table = a.rename({"score":"a"}).join(b.rename({"score":"b"}),on=pool.KEYS,validate="1:1").sort(pool.KEYS)
    table = pool.join_exact(table,data.r02_path,"score","r02")
    starts,_ = offsets(table["feed_id"].to_numpy())
    off = np.r_[starts,len(table)]
    half = .5*(within_feed(table["a"].to_numpy(),off)+within_feed(table["b"].to_numpy(),off))
    scores = .7*within_feed(half,off)+.3*table["r02"].to_numpy()
    path = args.run/"submission-half-adapted-r02.parquet"
    tmp = path.with_suffix(".partial")
    write_submission(table.select(pool.KEYS).with_columns(pl.Series("score",scores)),args.raw/"sample_submission.parquet",tmp)
    tmp.replace(path)
    print(path,pool.digest(path),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","test"))
    p.add_argument("--source",type=Path,default=Path(".cache/target040/graph192-601"))
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--r02-dir",type=Path,default=Path(".cache/target040/graph-pool"))
    p.add_argument("--items",type=Path,default=Path(".cache/target040/item-response/items.parquet"))
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--expanded",action="store_true")
    p.add_argument("--swap-loss",action="store_true",help="Mix full-list NDCG-weighted comparisons with click cross-entropy")
    p.add_argument("--encoder-dir",type=Path)
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--cuda-memory-gib",type=float,help="Bound CUDA allocator usage for a shared adapter")
    args = p.parse_args()
    args.run = args.source/(f"finetune-{args.step}" + ("-expanded" if args.expanded else "") +
                            trajectory.suffix(args.encoder_dir) + seed_suffix(args.seed) + ("-swap" if args.swap_loss else ""))
    args.run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.device=="cuda" and args.cuda_memory_gib is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,args.cuda_memory_gib*2**30/total))
    with (args.run/(args.action+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (train if args.action=="fit" else test)(args)
