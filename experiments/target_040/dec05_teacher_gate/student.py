"""Fit three matched native rankers to the calibrated teacher on new source buyers."""
from dataclasses import fields
import gc
import hashlib
import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training.train import TrainingRecipe

from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_native.train import MAX_FEEDS, SIZE_EDGES, POS_EDGES, DIST_EDGES, nuisance, source_loss
from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.train import store
from ..dec05_history_choice.evaluate import RICH, anchor
from ..dec05_native_ft.run import load_eval
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array
from .fit import DEST, inputs, predict, source

OUT = DEST/"student"
ARMS = ("original_logged", "calibrated_logged", "calibrated_random")
SEED = 120595
BATCH = 32


def memory_batch(batch, device):
    for field in fields(batch):
        x = getattr(batch, field.name)
        if isinstance(x, torch.Tensor):
            setattr(batch, field.name, x.to(device))
    return batch


def prepare(bare):
    meta = read_feeds("train")
    selected, raw, _, role, probability, report = source()
    rng = np.random.default_rng(SEED)
    held = np.sort(rng.choice(np.flatnonzero(role==1), 16384, replace=False))
    used = selected[held]
    feed_ids = used["feed_id"].to_numpy()
    # feed_id is the key used in the frozen split hash. The flat table need not be keyed by its row number.
    by_id = np.argsort(meta["feed_id"].to_numpy(), kind="stable")
    ids = by_id[np.searchsorted(meta["feed_id"].to_numpy()[by_id], feed_ids)]
    np.testing.assert_array_equal(meta["feed_id"].to_numpy()[ids], feed_ids)
    if np.any(np.diff(ids)<=0):
        raise ValueError("Shuffled source packing")
    probabilities, _, n, off, g = inputs(selected, raw, report["recipe"]["temperature"])
    rec = json.loads((DEST/"results.json").read_text())
    logs = predict(probabilities, np.ones((len(n), 1)), g, {"constant":np.asarray(rec["coefs"]["constant"])})
    row_mask = np.isin(np.arange(len(n)), held)[g]
    soft = {k: torch.from_numpy(v[row_mask]) for k,v in logs.items()}
    source_data = compact_subset(meta, ids, bare, "cpu", 256, scattered=True)
    attach("train", source_data, bare, ids)
    prob = probability[held]
    source_data.set_domain_mix(prob)
    off, fold = nuisance(meta, dict(roster=ids, prob=prob), np.arange(len(ids)))
    np.testing.assert_array_equal(source_data.feed_sizes, n[held])
    sha = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
    return source_data, prob, off, fold, soft, sha


def train(state, cfg, bare, device, parent, *, pseudo=False, sequence=False, buyer=False):
    if buyer:
        from .buyer_contrast import OUT as output, BuyerContrast as HistoryAuxiliary, ARMS as arms
    elif sequence:
        from .sequence_aux import OUT as output, SequenceAuxiliary as HistoryAuxiliary, ARMS as arms
    elif pseudo:
        from .pseudo_tune import OUT as output, HistoryAuxiliary
        arms = ("history_target", "history_permuted")
    else:
        output, arms = OUT, ARMS
    data, prob, table, folds, soft, roster = prepare(bare)
    if data.view != cfg.view:
        raise ValueError("Changed source input view")
    torch.manual_seed(SEED)
    rate = 5e-5
    plan = np.argsort(data.feed_sizes, kind="stable").reshape(-1, 256)
    rng = np.random.default_rng(SEED)
    groups = np.stack([r[rng.permutation(len(r))] for r in plan]).reshape(-1, BATCH)
    groups = groups[rng.permutation(len(groups))]
    posmass = 1-prob
    p = torch.from_numpy(prob).to(device)
    table = torch.from_numpy(table).to(device)
    fold = torch.from_numpy(folds.astype("i8")).to(device)
    yy = {k:v.to(device) for k,v in soft.items()}
    edges = [torch.as_tensor(z, device=device) for z in (SIZE_EDGES, POS_EDGES, DIST_EDGES)]
    recipe = TrainingRecipe.read(recipe_dir()/"student_wide.toml")
    audit = dict(feeds=len(prob), rows=data.n_candidates, fidx_sha=roster, steps=len(groups), initial_sha=digest(parent),
                 rate=rate, seed=SEED, optimizer_batch=BATCH, calibration_fit=42429, calibration_rows_reused=0,
                 temperature=recipe.position_temperature, arms=list(arms), source=state["record"]["arm"])
    if pseudo:
        audit.update(pseudo_weight=.30, pseudo_gap=[16,64], target_max=63, pseudo_steps=400,
                     real_control_sha=digest(OUT/"original_logged.pt"))
    if sequence:
        audit.update(causal_weight=.10, maximum_transitions=24, history_steps=400,
                     real_control_sha=digest(OUT/"original_logged.pt"))
    if buyer:
        audit.update(contrast_weight=.20, contrast_steps=400, negative="different known buyer, same newest category and history length bin",
                     real_control_sha=digest(OUT/"original_logged.pt"))
    (output/"protocol.json").write_text(json.dumps(audit, indent=2)+"\n")
    for arm in arms:
        file = output/f"{arm}.pt"
        if file.is_file():
            continue
        model = Ranker(cfg).to(device).train()
        model.load_state_dict(state["model"])
        opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
        aux = HistoryAuxiliary(data, device, arm) if (pseudo or sequence or buyer) else None
        if aux is not None and getattr(aux, "head", None) is not None:
            opt.add_param_group({"params":aux.head.parameters(), "weight_decay":0.0})
        checkpoint = output/f"{arm}-resume.pt"
        start = 0
        if checkpoint.is_file():
            partial = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
            if partial["protocol"] != audit:
                raise ValueError("Incompatible recovery checkpoint")
            model.load_state_dict(partial["model"])
            opt.load_state_dict(partial["opt"])
            if aux is not None:
                aux.restore(partial["history"])
            start = partial["step"]
        tag, domain = ("original","logged") if (pseudo or sequence or buyer) else arm.split("_")
        for i in range(start,len(groups)):
            ids = groups[i]
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:
                group["lr"] = rate*min(1., (i+1)/25)*(.25+.75*(1+np.cos(np.pi*i/len(groups)))/2)
            torch.manual_seed(SEED+10_000+i)
            for sub in np.array_split(ids, 8):
                host = data.gather(sub, with_positions=True)
                history = aux.draw(host) if aux is not None and i<400 else None
                batch = memory_batch(host, device)
                hard, pos = source_loss(model, batch, p, recipe, table, fold, edges, yy["original" if tag=="original" else "constant"],
                                        distillation_domain=domain, return_terms=True)
                loss = hard*(MAX_FEEDS/BATCH) + pos*float(posmass[sub].sum()/max(1e-8, posmass[ids].sum()))
                loss.backward()
                if history is not None:
                    aux.backward(model, history, device)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if i%64==0 and not torch.isfinite(norm).item():
                raise ValueError("Nonfinite student gradient")
            opt.step()
            if (i+1)%128==0:
                progress = dict(protocol=audit, step=i+1, model=model.state_dict(), opt=opt.state_dict())
                if aux is not None:
                    progress["history"] = aux.state()
                store(checkpoint, progress)
                print(arm, i+1, len(groups), "steps", flush=True)
        store(file, model.state_dict())
        if aux is not None:
            (output/f"{arm}-counts.json").write_text(json.dumps(aux.counts)+"\n")
        del model, opt
        gc.collect()
    return audit


def export_predictions(cfg, bare, device, output, arms):
    model = Ranker(cfg).to(device).eval()
    for split in ("val", "test"):
        todo = [a for a in arms if not (output/f"{a}-{split}.npy").exists()]
        if not todo:
            continue
        data = load_eval(split, bare, "cpu")
        for arm in todo:
            model.load_state_dict(torch.load(output/f"{arm}.pt", weights_only=True, map_location="cpu", mmap=True))
            out = np.full(data.n_candidates, np.nan, "f4")
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
                for ids in data.plan_batches(np.arange(data.n_feeds), 2048, 24):
                    b = memory_batch(data.gather(ids), device)
                    idx = b.candidate_row[b.candidate_mask].cpu().numpy()
                    out[idx] = model(b)[b.candidate_mask].float().cpu().numpy()
            if not np.isfinite(out).all():
                raise ValueError("Unfilled score vector")
            write_array(output/f"{arm}-{split}.npy", out)
            print("Predicted", split, arm, flush=True)
        del data


def evaluate(cfg, bare, device):
    val, vg, labels, test, keys, masks, clean = split_data()
    n = val["M"].to_numpy()
    y = labels["target"].to_numpy()
    export_predictions(cfg, bare, device, OUT, ARMS)
    parent = json.loads((RICH/"exam-adapted/teacher-choice.json").read_text())["checkpoint"]
    predictions={a:np.load(OUT/f"{a}-val.npy") for a in ARMS}
    predictions["parent"] = np.load(RICH/f"exam-adapted/{parent}-val.npy")
    result, per = dict(metrics={}, paired={}), {}
    for tag, arr in predictions.items():
        result["metrics"][tag], signature=scores.official_report(labels, arr, val, vg, {**masks, "clean":clean})
        per[tag] = score(n, y, arr)
        for k,m in masks.items():
            np.testing.assert_allclose(per[tag][m].mean(),result["metrics"][tag][k],atol=2e-10,rtol=0.)
    for arm, ref in [(ARMS[1], ARMS[0]), (ARMS[2],ARMS[1]), (ARMS[2],"parent")]:
        result["paired"][arm+"-vs-"+ref] = {k:blend.pair(per[arm][m],per[ref][m],val["user_id"].to_numpy()[m],
                                                        val["feed_id"].to_numpy()[m]) for k,m in masks.items()}
    chosen = max(ARMS, key=lambda a:result["metrics"][a]["clean"])
    result.update(scorer=signature, selected_on_early=chosen, protocol=json.loads((OUT/"protocol.json").read_text()))
    result["fixed_mix"] = {}
    z = zscore(predictions[chosen], n)
    for stage, m in [("oof",masks["all"]),("temporal",masks["late"])]:
        base = anchor("strict_cohort",stage,n)
        s = .875*base+.125*z
        measured,_=scores.official_report(labels,s,val,vg,{"held":m})
        result["fixed_mix"][stage]=dict(ndcg=measured["held"], versus_anchor=blend.pair(
            score(n,y,s)[m],score(n,y,base)[m],val["user_id"].to_numpy()[m],val["feed_id"].to_numpy()[m]))
    tn = test["M"].to_numpy()
    s = .875*anchor("strict_cohort","test",tn)+.125*zscore(np.load(OUT/f"{chosen}-test.npy"),tn)
    result["submission"] = blend.serialize_submission(OUT/"submission.parquet",s,keys,blend.TEMPLATE)
    (OUT/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["metrics"], result["fixed_mix"], flush=True)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    _,total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(1.7*1024**3/total)
    selected = json.loads((RICH/"exam-adapted/teacher-choice.json").read_text())["checkpoint"]
    parent = RICH/f"exam-adapted/{selected}.pt"
    state = torch.load(parent, weights_only=True, map_location="cpu")
    cfg = RankerConfig.from_dict(state["config"])
    bare = InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    if not all((OUT/f"{a}.pt").is_file() for a in ARMS):
        train(state, cfg, bare, device, parent)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(cfg, bare, device)


if __name__ == "__main__":
    main()
