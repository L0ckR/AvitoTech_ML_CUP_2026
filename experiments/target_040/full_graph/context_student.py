"""Compare matched click-only and distilled students with production-time slate context."""
import argparse
from copy import copy, deepcopy
from dataclasses import replace
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.data import flatten
from avito_ranker.data.loader import plan_batches
from avito_ranker.model import build_ranker
from avito_ranker.training.loss import distillation_target, listwise_loss, production_order_loss
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..history_joint.dense import NEGATIVES, DenseHistoryObjective, history_items, transitions
from ..reference_inputs.blocks import Source, order
from ..swing.measure import ndcg, offsets
from ..trajectory.adapter import WindowScores
from ..trajectory.causal_encoder import source_blocks
from ..warm_adaptation.run import within_feed
from . import finetune, pool
from .context_blocks import CONTEXT, ContextBlock, training_moments
from .folds import save_frame
from .train import atomic_save


ARMS = ("click", "distilled")
HISTORY_ARMS = ("shuffled_history", "next_history")
POLICY_ARMS = ("shuffled_policy", "inferred_policy")
PSEUDO_ARMS = ("other_history", "own_history")
WINDOW_ARMS = ("start_query","history_query")
SUBLIST_ARMS = ("full_teacher", "subset_teacher")
MILESTONES = (32, 128, 256)


def trial_arms(objective):
    return {"teacher": ARMS, "history": HISTORY_ARMS, "short_policy": POLICY_ARMS, "pseudo": PSEUDO_ARMS,
            "window_encoder":WINDOW_ARMS, "sublist":SUBLIST_ARMS}[objective]


def policy_table(src, folder, plan):
    path = folder / "train.parquet"
    info = json.loads((folder / "receipt.json").read_text())
    if pool.digest(path) != info["probability_sha"] or not set(plan).issubset(info["blocks"]) or info["bins"] != [10,20,35,50]:
        raise ValueError("Short-policy source or block coverage differs")
    frame = pl.read_parquet(path)
    ids = frame["fidx"].to_numpy()
    if not np.array_equal(frame["feed_id"].to_numpy(),src.feeds["feed_id"].to_numpy()[ids]) or not np.array_equal(
            src.n[ids],frame["size"].to_numpy()) or len(np.unique(ids)) != len(ids):
        raise ValueError("Short-policy rows disagree with training indices")
    p = np.full((len(src.n),2), np.nan, dtype="f4")
    p[ids] = frame.select("shuffled","actual").to_numpy()
    return p, info["probability_sha"]


def base(args, step):
    spec = copy(args)
    spec.step = step
    return finetune.source(spec)


def exclude_users():
    users = np.unique(np.concatenate([flatten.read_feeds(s)["user_id"].to_numpy() for s in ("val", "test")]))
    return users[users > 0]


def make_optimizer(model, args):
    base_params, extra_params, pseudo_params = [], [], []
    for name, tensor in model.named_parameters():
        if name.startswith("pseudo_head."):
            pseudo_params.append(tensor)
        else:
            (extra_params if name.startswith("finetune_mlp.") else base_params).append(tensor)
    groups = [{"params":base_params,"lr":args.lr},{"params":extra_params,"lr":args.lr*6}]
    if pseudo_params:
        groups.append({"params":pseudo_params,"lr":args.lr,"weight_decay":0.})
    return torch.optim.AdamW(groups,weight_decay=.02,fused=args.device=="cuda")


def attach_query(batch, pair, arm):
    if pair is None:
        return batch
    values=pair[WINDOW_ARMS.index(arm)][batch.candidate_row].masked_fill(~batch.candidate_mask[...,None],0)
    return replace(batch,finetune_extras=torch.cat([batch.finetune_extras,values],dim=-1))


@torch.inference_mode()
def predict(src, models, mean, std, device, window=None):
    pieces = []
    for part in order(len(src.n), src.split):
        block = ContextBlock(src, part, device, mean, std)
        s = block.s
        pair = window.block(src,int(part),s,device) if window is not None else None
        scores = {k: np.full(len(s.iid), np.nan, "f4") for k in models}
        for ids in plan_batches(s.size, np.arange(len(s)), max_candidates=4800, max_feeds=64):
            batch = block.gather(ids)
            dense = next(iter(models.values())).dense_features(batch)
            rows = batch.candidate_row[batch.candidate_mask].cpu().numpy()
            with torch.autocast(device, dtype=torch.bfloat16):
                for name, model in models.items():
                    logits = model(attach_query(batch,pair,name), dense)
                    scores[name][rows] = logits[batch.candidate_mask].float().cpu().numpy()
        if not all(np.isfinite(v).all() for v in scores.values()):
            raise ValueError("Missing student scores")
        pieces.append(pl.DataFrame(dict(feed_id=np.repeat(s.feed, s.size), item_id=s.iid, **scores)))
    return pl.concat(pieces).sort(pool.KEYS)


def evaluate(args, models, mean, std, step, window=None):
    path = args.run/f"students-{step}-val.parquet"
    result = predict(Source("val"), models, mean, std, args.device,window)
    save_frame(result, path)
    result = result.join(validation.read_labels(args.raw), on=pool.KEYS, how="left", validate="1:1", maintain_order="left")
    result = result.join(flatten.read_feeds("val").select("feed_id", "user_id"), on="feed_id",
                         how="left", validate="m:1", maintain_order="left")
    if result.height != validation.EXPECTED["all"][1] or result.null_count().to_numpy().any():
        raise ValueError("Incomplete validation keys")
    for name, n in (("anchor", args.anchor), ("teacher", args.teacher)):
        result = pool.join_exact(result, args.source/f"mean-{n}-val.parquet", "score", name)
    f, y, t, u = [result[k].to_numpy() for k in ("feed_id", "target", "timestamp", "user_id")]
    starts, _ = offsets(f)
    off = np.r_[starts, len(f)]
    control, treatment = models.keys()
    z = {k: within_feed(result[k].to_numpy(), off) for k in [*models, "anchor", "teacher"]}
    for arm in models:
        z["teacher_" + arm] = .5 * (z["teacher"] + z[arm])
        if args.objective == "short_policy":
            eligible = (np.diff(off) >= 10) & (np.diff(off) < 50)
            z["teacher_" + arm] = np.where(np.repeat(eligible,np.diff(off)),z["teacher_" + arm],z["teacher"])
    values = {k: ndcg(f, y, v) for k, v in z.items()}
    archive = pl.DataFrame(dict(feed_id=f[starts])).join(
        pl.read_parquet(validation.ARCHIVE, columns=["feed_id","issued_swa512"]), on="feed_id",
        how="left", validate="1:1", maintain_order="left")["issued_swa512"].to_numpy()
    waves = {}
    for name, mask in (("all", np.ones(len(starts), bool)),
                       ("early", (t[starts] > validation.FIT_END) & (t[starts] <= validation.TUNE_END)),
                       ("late", t[starts] > validation.TUNE_END)):
        vals = {k: v[mask] for k, v in values.items()}
        pairs = [(treatment, control), ("teacher_"+treatment, "teacher"), ("teacher_"+treatment, "teacher_"+control)]
        if name != "all":
            vals["issued_swa512"] = archive[mask]
            pairs.append(("teacher_"+treatment, "issued_swa512"))
        if mask.sum() != validation.EXPECTED[name][0] or not all(np.isfinite(v).all() for v in vals.values()):
            raise ValueError("Incomplete official wave")
        waves[name] = dict(feeds=int(mask.sum()), ndcg={k: float(v.mean()) for k,v in vals.items()},
                           paired={a+"_minus_"+b:pool.pair(vals[a],vals[b],u[starts][mask],f[starts][mask]) for a,b in pairs})
        if args.objective == "short_policy":
            subset = mask & eligible
            waves[name]["trained_lengths"] = dict(feeds=int(subset.sum()),
                ndcg={k:float(v[subset].mean()) for k,v in values.items()},
                paired=pool.pair(values[treatment][subset],values[control][subset],u[starts][subset],f[starts][subset]))
    weight = args.run/f"students-{step}.pt"
    record = dict(waves=waves, score_sha=pool.digest(path), weights_sha=pool.digest(weight),
                  progress=torch.load(weight, map_location="cpu", weights_only=True)["progress"])
    write_json(args.run/f"result-{step}.json", record)
    write_json(Path(__file__).with_name(f"{args.run.name}-{step}.json"), record)
    print("validation", step, {k:v["ndcg"] for k,v in waves.items()}, flush=True)


def create_student(anchor, args):
    extra_count = 0 if args.objective == "sublist" else len(CONTEXT)+(2 if args.objective=="window_encoder" else 0)
    model = build_ranker(anchor, n_finetune_extras=extra_count)
    if args.objective == "history":
        model.aux_history = DenseHistoryObjective(model.config.d_model)
    if args.objective == "pseudo":
        from ..history_joint.pseudo_slates import sampler
        model.pseudo_head = sampler().PseudoHead()
    return model.to(args.device)


def train(args):
    anchor, anchor_sha = base(args, args.anchor)
    teacher_ckpt, teacher_sha = base(args, args.teacher)
    teacher = build_ranker(teacher_ckpt).to(args.device).eval().requires_grad_(False)
    src = Source("train")
    plan = order(len(src.n), "train")[:max(MILESTONES)].tolist()
    window = WindowScores(args.encoder_dir) if args.objective=="window_encoder" else None
    if window is not None:
        plan = [p for p,_ in source_blocks(src.feeds["timestamp"].to_numpy(),window.before_day,max(MILESTONES))]
    banned = exclude_users()
    mean, std = training_moments(src, plan[:8], banned)
    torch.manual_seed(args.seed)
    predicting_history = args.objective == "history"
    comparing_policy = args.objective == "short_policy"
    pseudo = args.objective == "pseudo"
    sublist = args.objective == "sublist"
    arms = trial_arms(args.objective)
    first = create_student(anchor, args)
    models = {arms[0]: first, arms[1]: deepcopy(first)}
    opts = {k: make_optimizer(m, args) for k,m in models.items()}
    avg = {k: AveragedModel(m, multi_avg_fn=get_ema_multi_avg_fn(.99)) for k,m in models.items()}
    spec = dict(anchor_sha=anchor_sha, teacher_sha=teacher_sha, context=CONTEXT, plan=plan, seed=args.seed,
                lr=args.lr, extras_lr=args.lr*6, max_feeds=args.max_feeds, max_candidates=args.max_candidates,
                ema=.99, teacher_weight=.5, position_temperature=10., position_weight=.5,
                device=args.device, warmup_steps=100, excluded_users=len(banned),
                excluded_sha=hashlib.sha256(banned.tobytes()).hexdigest(), mean=mean.tolist(), std=std.tolist())
    job = args.run/"resume.pt"
    progress = dict(blocks=0, updates=0, feeds=0, candidates=0)
    if sublist:
        from ..function_matching import graph_subsets, objective
        spec.update(context=[], teacher_weight=0., subset_fraction=.75, subset_distill_weight=.5,
                    subset_sha=pool.digest(Path(graph_subsets.__file__)),
                    distillation_sha=pool.digest(Path(objective.__file__)))
        progress.update(subset_candidates=0, teacher_tv_sum=0.)
    if predicting_history:
        spec.update(teacher_weight=0., history_weight=.1, negatives=NEGATIVES, target_type=1, target_source=1)
        progress["transitions"] = 0
    if comparing_policy:
        policy, signature = policy_table(src,args.policy,plan)
        spec.update(teacher_weight=0., short_policy_sha=signature, eligible_lengths=[10,49])
    if pseudo:
        from ..history_joint import pseudo_slates
        spec.update(pseudo_sampler_sha=pool.digest(Path(pseudo_slates.sampler().__file__)),
                    pseudo_bridge_sha=pool.digest(Path(pseudo_slates.__file__)),pseudo_weight=.3,pseudo_gap=[16,64],
                    pseudo_target_max=63)
        progress.update(pseudo_feeds=0,swapped_histories=0)
    if window is not None:
        spec.update(teacher_weight=0.,encoder_sha=window.model_sha,encoder_corpus_sha=window.corpus_sha,
                    latest_encoder_snapshot=window.last_snapshot,encoder_inputs=["raw_div_8","within_feed_z"],
                    training_labels="observed clicks for both query arms")
    if job.exists():
        saved = torch.load(job, map_location="cpu", weights_only=True)
        if saved["spec"] != spec:
            raise ValueError("Student recipe changed while resuming")
        progress = saved["progress"]
        for k in arms:
            models[k].load_state_dict(saved["models"][k])
            avg[k].load_state_dict(saved["ema"][k])
            opts[k].load_state_dict(saved["optimizers"][k])
        del saved
    else:
        write_json(args.run/"recipe.json", spec)
    for j in range(progress["blocks"] + 1, args.stop + 1):
        part = plan[j-1]
        block = ContextBlock(src, part, args.device, mean, std)
        s = block.s
        pair = window.block(src,int(part),s,args.device) if window is not None else None
        ids_by_slot = history_items(src, block) if predicting_history else None
        observed = torch.zeros((), dtype=torch.long, device=args.device)
        if sublist:
            teacher_shift = torch.zeros((),dtype=torch.float64,device=args.device)
        ids = np.flatnonzero(~np.isin(s.uid, banned))
        if comparing_policy:
            ids = ids[(s.size[ids] >= 10) & (s.size[ids] < 50)]
            fr, _, _ = src.ranges(part)
            local = policy[fr]
            if not np.array_equal(ids,np.flatnonzero(np.isfinite(local).all(1))):
                raise ValueError("Missing short-policy assignments for eligible source feeds")
        batches = plan_batches(s.size, ids, args.max_candidates, args.max_feeds, True, np.random.default_rng(args.seed+j))
        for take in batches:
            batch = block.gather(take)
            dense = teacher.dense_features(batch)
            mask, clicks = batch.candidate_mask, batch.target
            step = progress["updates"] + 1
            if predicting_history:
                selected = transitions(s, ids_by_slot, take, args.seed*100003 + step).tensors(args.device)
            elif not comparing_policy and window is None:
                with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16):
                    reference = teacher(batch, dense)
                if sublist:
                    reduced, slots = graph_subsets.draw(batch,args.seed*100003+step,spec["subset_fraction"])
                    reduced_dense = teacher.dense_features(reduced)
                    with torch.no_grad(), torch.autocast(args.device,dtype=torch.bfloat16):
                        recomputed = teacher(reduced,reduced_dense)
                    restricted = reference.gather(1,slots)
                    reduced_targets = dict(zip(SUBLIST_ARMS,(restricted,recomputed),strict=True))
                    probabilities = [x.float().masked_fill(~reduced.candidate_mask,-torch.inf).softmax(1)
                                     for x in reduced_targets.values()]
                    teacher_shift += .5*(probabilities[0]-probabilities[1]).abs().sum(dtype=torch.float64)
                    observed += reduced.candidate_mask.sum()
                else:
                    soft = distillation_target(clicks, reference, mask, .5)
            synthetic = pseudo_slates.draw(block,batch,args.seed*100003+step) if pseudo else None
            if synthetic is not None:
                own,other,_,counts = synthetic
                for key,number in counts.items():
                    progress[key] += number
            for k in arms:
                # Both arms see the same dropout and the same candidate set.
                torch.manual_seed(args.seed*100003 + step)
                model, opt = models[k], opts[k]
                opt.zero_grad(set_to_none=True)
                member_batch = attach_query(batch,pair,k)
                if comparing_policy:
                    per_feed = torch.as_tensor(local[take,arms.index(k)], device=args.device)
                    member_batch = replace(batch,domain_mix=torch.stack((1-per_feed,per_feed,torch.zeros_like(per_feed)),dim=1))
                with torch.autocast(args.device, dtype=torch.bfloat16):
                    logits, pos = model(member_batch, dense, with_position_scores=True)
                main = listwise_loss(logits, soft if k == "distilled" or pseudo else clicks, mask, args.max_feeds)
                aux = production_order_loss(pos, batch.position, mask, member_batch.domain_mix[:,0], 10., .5)
                if predicting_history:
                    with torch.autocast(args.device, dtype=torch.bfloat16):
                        history_loss, count = model.aux_history(model, batch, selected, k == arms[0], args.max_feeds)
                    aux = aux + .1 * history_loss
                    if k == arms[1]:
                        observed += count.detach()
                (main + aux).backward()
                if sublist:
                    with torch.autocast(args.device,dtype=torch.bfloat16):
                        subset_logits = model(reduced,reduced_dense)
                    subset_loss = objective.distill_loss(subset_logits,reduced_targets[k],reduced.candidate_mask)
                    (spec["subset_distill_weight"]*len(take)/args.max_feeds*subset_loss).backward()
                if synthetic is not None:
                    history_batch = own if k==arms[1] else other
                    synthetic_dense = model.dense_features(history_batch)
                    with torch.autocast(args.device,dtype=torch.bfloat16):
                        historical = model(history_batch,synthetic_dense)
                    historical = historical + model.pseudo_head(history_batch.candidate_unit,history_batch.candidate_category)
                    historical_loss = listwise_loss(historical,history_batch.target,history_batch.candidate_mask,args.max_feeds)
                    (.3*historical_loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                for group, scale in zip(opt.param_groups, (1.,6.,1.) if pseudo else (1.,6.), strict=True):
                    group["lr"] = args.lr * scale * min(1., step/100)
                opt.step()
                avg[k].update_parameters(model)
            progress["updates"] = step
        progress["blocks"] = j
        progress["feeds"] += len(ids)
        progress["candidates"] += int(s.size[ids].sum())
        if predicting_history:
            progress["transitions"] += int(observed)
        if sublist:
            progress["subset_candidates"] += int(observed)
            progress["teacher_tv_sum"] += float(teacher_shift)
        del block
        if j % 4 == 0 or j == args.stop:
            atomic_save(job, dict(spec=spec, progress=progress, models={k:m.state_dict() for k,m in models.items()},
                                  ema={k:m.state_dict() for k,m in avg.items()},
                                  optimizers={k:o.state_dict() for k,o in opts.items()}))
            write_json(args.run/"progress.json", progress)
            print("source", progress, flush=True)
        if j in MILESTONES:
            path = args.run/f"students-{j}.pt"
            atomic_save(path, dict(spec=spec, progress=progress, model={k:m.module.state_dict() for k,m in avg.items()}))
            evaluate(args, {k:m.module.eval() for k,m in avg.items()}, mean, std, j,window)


def forecast(args):
    step = args.stop
    record = args.run/f"students-{step}.pt"
    saved = torch.load(record, map_location="cpu", weights_only=True)
    spec = saved["spec"]
    anchor, anchor_sha = base(args, args.anchor)
    _, teacher_sha = base(args, args.teacher)
    if anchor_sha != spec["anchor_sha"] or teacher_sha != spec["teacher_sha"]:
        raise ValueError("Source checkpoints no longer match the student")
    models = {}
    arms = trial_arms(args.objective)
    window = WindowScores(args.encoder_dir) if args.objective=="window_encoder" else None
    if window is not None and (window.model_sha!=spec["encoder_sha"] or window.corpus_sha!=spec["encoder_corpus_sha"]):
        raise ValueError("The source-window encoder no longer matches the two ranking arms")
    for arm in arms:
        model = create_student(anchor, args).eval()
        model.load_state_dict(saved["model"][arm])
        models[arm] = model
    mean, std = [np.asarray(spec[k], "f4") for k in ("mean", "std")]
    if args.action == "val":
        evaluate(args, models, mean, std, step,window)
        return
    report = json.loads((args.run/f"result-{step}.json").read_text())
    if pool.digest(record) != report["weights_sha"]:
        raise ValueError("Student checkpoint differs from its validation counterpart")
    pred = predict(Source("test"), models, mean, std, args.device,window)
    graph = args.source/f"mean-{args.teacher}-test.parquet"
    gr_val = args.source/f"mean-{args.teacher}-val.parquet"
    pool.verify_model_pair(gr_val, graph, json.loads(gr_val.with_suffix(".json").read_text())["prediction_sha256"])
    pred = pool.join_exact(pred, graph, "score", "teacher")
    starts, _ = offsets(pred["feed_id"].to_numpy())
    off = np.r_[starts, len(pred)]
    score = .5 * (within_feed(pred["teacher"].to_numpy(), off) + within_feed(pred[arms[1]].to_numpy(), off))
    if args.objective == "short_policy":
        n = np.diff(off)
        score = np.where(np.repeat((n>=10)&(n<50),n),score,within_feed(pred["teacher"].to_numpy(),off))
    dest = args.run/f"submission-student-{step}.parquet"
    temp = dest.with_suffix(".partial")
    write_submission(pred.select(pool.KEYS).with_columns(pl.Series("score", score)), args.raw/"sample_submission.parquet", temp)
    temp.replace(dest)
    write_json(dest.with_suffix(".json"), dict(weights_sha=pool.digest(record), score_sha=pool.digest(dest),
                                               matching_val_sha=report["score_sha"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "val", "test"))
    p.add_argument("--objective", choices=("teacher", "history", "short_policy", "pseudo", "window_encoder", "sublist"), default="teacher")
    p.add_argument("--encoder-dir",type=Path)
    p.add_argument("--policy", type=Path, default=Path(".cache/target040/reference-inputs/short-policy"))
    p.add_argument("--source", type=Path, default=Path(".cache/target040/graph192-601"))
    p.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    p.add_argument("--anchor", type=int, default=128)
    p.add_argument("--teacher", type=int, default=256)
    p.add_argument("--stop", type=int, choices=MILESTONES, default=256)
    p.add_argument("--seed", type=int, default=4567)
    p.add_argument("--lr", type=float, default=.0001)
    p.add_argument("--max-feeds", type=int, default=64)
    p.add_argument("--max-candidates", type=int, default=4800)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--cuda-memory-gib", type=float, default=3.8)
    args = p.parse_args()
    if (args.objective=="window_encoder")!=bool(args.encoder_dir):
        p.error("Use --encoder-dir with the time-censored window_encoder experiment")
    prefix = {"teacher":"student","history":"dense-history","short_policy":"short-policy","pseudo":"pseudo-slates",
              "window_encoder":"window-encoder","sublist":"function-match"}[args.objective]
    if args.encoder_dir:
        prefix += "-"+args.encoder_dir.parent.parent.name+"-"+args.encoder_dir.name
    args.run = args.source/f"{prefix}-{args.anchor}-{args.teacher}"
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1., args.cuda_memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
    with (args.run/(args.action+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (train if args.action == "train" else forecast)(args)
