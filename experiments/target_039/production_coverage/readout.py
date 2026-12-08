"""Compare matched production diversity with repeated feeds in the r02 last layer."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.domain_heads.measure import listnet
from experiments.target_039.frozen_readout.measure import ANCHOR, FEATURES, ROOT, VAL, representations
from experiments.target_039.observation_model.neural_cache import SOURCE, load_data
from experiments.target_039.observation_model.neural_probe import FeedLoss, load_part
from experiments.target_039.production_coverage.plan import build_plan, read_metadata
from experiments.target_039.terminal_mask.measure import ABSOLUTE_BOUNDS, evaluate
from neural_model import HistoryRanker
from neural_train import FIT_END

HERE = Path(__file__).resolve().parent
CACHE = Path("/tmp/avito-observation-neural-039")
RESUME = Path("/tmp/avito-fulltrain/results/train-r02/seed-666/pretrain-last.pt")
PRIORS = ROOT / "solution/item_priors.parquet"
SEEDS = (666, 42)
ARMS = ("wide", "repeat")
BATCH = 64
EXPOSURES = 8192


def write_json(path, value):
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def load_anchor():
    archive = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    resumed = torch.load(RESUME, map_location="cpu", weights_only=True)
    if archive["epoch"] != 0 or resumed["pretrain_epoch"] != 1:
        raise ValueError("Expected the original production pass")
    model = HistoryRanker(**archive["model_params"])
    model.load_state_dict(archive["state_dict"])
    model.eval()
    if any(not torch.equal(value, resumed["state_dict"][key]) for key, value in model.state_dict().items()):
        raise ValueError("Resume and inference weights differ")
    return model, archive, resumed


def source_plans():
    sources = sorted((SOURCE / "impressions").glob("*.parquet"))
    if len(sources) != 16 or any(not (FEATURES.parent / "train" / path.name).is_file() for path in sources):
        raise ValueError("Expected the 16 local raw production shards and their matching features")
    r = pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
    cutoff = r.select(pl.col("timestamp").min()).collect().item()
    known = r.filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0)).select("user_id").unique().collect()
    users = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in sources])
    eligible = read_metadata(sources).join(users.join(known,on="user_id",how="anti").select("feed_id"),
                                           on="feed_id", how="semi")
    if eligible["timestamp"].max() >= cutoff:
        raise ValueError("Production continuation must precede randomized adaptation")
    plans = {
        seed: build_plan(eligible, seed=seed, exposures=EXPOSURES, batch_size=BATCH)
        for seed in SEEDS
    }
    selected = np.unique(np.concatenate([plan["wide"].ravel() for plan in plans.values()]))
    return sources, eligible.filter(pl.col("feed_id").is_in(pl.Series(selected).implode())), plans


def encode_part(path, ids, model, archive, work, provenance):
    part = work / path.name.split("-")[1]
    part.mkdir(parents=True, exist_ok=True)
    feature_path = FEATURES.parent / "train" / path.name
    expected = {
        **provenance, "source_sha256":digest(path), "feature_sha256":digest(feature_path),
        "selection_sha256":hashlib.sha256(np.sort(ids).astype(np.int64).tobytes()).hexdigest(),
    }
    receipt = part / "receipt.json"
    names = ("encoded.parquet", "encoded.npy")
    if receipt.is_file():
        cached = json.loads(receipt.read_text())
        if cached["inputs"] != expected or cached["files"] != {name:digest(part / name) for name in names}:
            raise ValueError(f"Production cache inputs differ in {part}")
        return load_part(part, "encoded")
    feed_ids = pl.Series(ids).implode()
    with TemporaryDirectory(dir=work) as scratch:
        raw = Path(scratch) / path.name
        pl.scan_parquet(path).filter(pl.col("feed_id").is_in(feed_ids)).sink_parquet(raw)
        subset = pl.scan_parquet(feature_path).filter(pl.col("feed_id").is_in(feed_ids)).collect()
        data = load_data(SOURCE, subset, archive, [raw])
    np.testing.assert_array_equal(np.sort(data.feeds["feed_id"].to_numpy()), np.sort(ids))
    raw, hidden, _ = representations(model, data, batch_size=24)
    frame = data.keys.with_columns(
        pl.Series("target",data.targets.numpy().astype(np.int8)),
        pl.Series("pos",data.positions.numpy()), pl.Series("raw",raw),
    ).join(data.feeds, on="feed_id", how="left", validate="m:1", maintain_order="left")
    for name in names:
        temporary = part / f"{name}.partial"
        with temporary.open("wb") as stream:
            if name.endswith(".npy"):
                np.save(stream, hidden, allow_pickle=False)
            else:
                frame.write_parquet(stream)
        temporary.replace(part / name)
    write_json(receipt, {"inputs":expected, "files":{name:digest(part / name) for name in names}})
    print(json.dumps({"encoded_part":path.name, "feeds":len(ids), "rows":len(frame)}), flush=True)
    return frame, hidden


def pack(frame, hidden, position=None):
    loss = FeedLoss(frame)
    feed_ids = frame["feed_id"].to_numpy()[loss.starts]
    bias = np.zeros(len(frame), dtype=np.float32)
    if position is not None:
        bias = position[np.searchsorted(ABSOLUTE_BOUNDS, frame["pos"].to_numpy(), side="left")]
    return SimpleNamespace(ids=feed_ids, starts=loss.starts, sizes=loss.counts,
                           hidden=hidden, target=loss.target, bias=bias)


def as_positions(ids, plan):
    order = np.argsort(ids)
    ordered = ids[order]
    rank = np.searchsorted(ordered, plan)
    if (rank >= len(ordered)).any() or not np.array_equal(ordered[rank], plan):
        raise ValueError("The plan refers to a feed outside the encoded source")
    return order[rank]


def draw(data, batch):
    widths = data.sizes[batch]
    group = np.repeat(np.arange(len(batch)), widths)
    offsets = np.r_[0, widths.cumsum()[:-1]]
    rows = data.starts[batch][group] + np.arange(len(group)) - offsets[group]
    return (torch.from_numpy(data.hidden[rows]), torch.from_numpy(data.target[rows]),
            torch.from_numpy(data.bias[rows]), torch.from_numpy(group))


def inherited_optimizer(head, model, resumed):
    source = resumed["optimizer"]
    original = source["param_groups"][0]
    positions = {name:i for i, (name, _) in enumerate(model.named_parameters())}
    ids = [original["params"][positions[f"head.{len(model.head)-1}.{key}"]] for key in ("weight","bias")]
    optimizer = torch.optim.AdamW(head.parameters())
    optimizer.load_state_dict({
        "state":{j:copy.deepcopy(source["state"][key]) for j,key in enumerate(ids)},
        "param_groups":[{**original, "params":[0,1]}],
    })
    return optimizer


def fit(head, data, plan, optimizer):
    losses = []
    for batch in plan:
        features, target, bias, group = draw(data, batch)
        optimizer.zero_grad(set_to_none=True)
        value = listnet(head(features).flatten()+bias, target, group, len(batch))
        if not value.isfinite():
            raise ValueError("Nonfinite ListNet loss")
        value.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(value.detach()))
    return {"updates":len(losses), "mean_listnet":float(np.mean(losses))}


def score(head, held, hidden):
    weight = head.weight.detach().numpy().reshape(-1)
    values = hidden @ weight + head.bias.detach().item()
    return held.select("feed_id","item_id","target").with_columns(pl.Series("score",values)).sort("feed_id","item_id")


def check_head(model, frame, hidden):
    n = min(4096, len(frame))
    values = hidden[:n] @ model.head[-1].weight.detach().numpy().reshape(-1) + model.head[-1].bias.detach().item()
    np.testing.assert_allclose(values, frame["raw"].to_numpy()[:n], rtol=1e-5, atol=2e-6)


def run(work):
    work.mkdir(parents=True, exist_ok=True)
    model, archive, resumed = load_anchor()
    paths, selected, plans = source_plans()
    provenance = {
        "anchor_sha256":digest(ANCHOR), "resume_sha256":digest(RESUME), "priors_sha256":digest(PRIORS),
        "code_sha256":digest(__file__), "plan_code_sha256":digest(HERE / "plan.py"),
    }
    cache_manifest = json.loads((CACHE / "manifest.json").read_text())
    if cache_manifest["anchor_sha256"] != provenance["anchor_sha256"]:
        raise ValueError("Randomized frozen hidden states use a different anchor")
    encode = [encode_part(path, ids, model, archive, work, provenance)
              for path in paths
              if len(ids := selected.filter(pl.col("part") == path.name)["feed_id"].to_numpy())]
    if not encode:
        raise ValueError("Source planner did not select any prepared production shards")
    p_frame = pl.concat([frame for frame, _ in encode])
    p_x = np.concatenate([hidden for _, hidden in encode])
    p = pack(p_frame,p_x,resumed["position_bias_state"]["weight"].flatten().numpy())
    r_frame, r_x = load_part(CACHE,"validation")
    check_head(model,r_frame,r_x)
    check_head(model,p_frame,p_x)
    held_mask = r_frame["timestamp"].to_numpy() > FIT_END
    held = r_frame.filter(held_mask)
    excluded = held.filter(pl.col("user_id") > 0)["user_id"].unique().to_numpy()
    fit_mask = ~held_mask & ~np.isin(r_frame["user_id"].to_numpy(), excluded)
    r = pack(r_frame.filter(fit_mask),r_x[fit_mask])
    if (len(r.ids), held["feed_id"].n_unique(), len(held)) != (7533,6880,662210):
        raise ValueError("Randomized pilot data changed")
    print(json.dumps({"encoded_p_feeds":len(p.ids), "encoded_p_candidates":len(p_frame), "r_fit_feeds":len(r.ids)}),flush=True)
    reference = held.select("feed_id","timestamp","user_id").unique()
    held_x = r_x[held_mask]
    predicted = {"anchor":score(model.head[-1],held,held_x)}
    receipts = {}
    for seed, plan in plans.items():
        r_order = np.random.default_rng(seed).permutation(len(r.ids))
        r_order = r_order[np.argsort(r.sizes[r_order]//32,kind="stable")]
        r_plan = np.split(r_order,np.arange(BATCH,len(r_order),BATCH))
        receipts[seed] = {}
        for arm in ("r_only", *ARMS):
            layer = copy.deepcopy(model.head[-1])
            row = {}
            if arm != "r_only":
                p_plan = as_positions(p.ids, plan[arm])
                other = as_positions(p.ids, plan["repeat" if arm=="wide" else "wide"])
                np.testing.assert_array_equal(p.sizes[p_plan],p.sizes[other])
                optimizer = inherited_optimizer(layer,model,resumed)
                row["production"] = fit(layer,p,p_plan,optimizer)
                predicted[f"{arm}_P_{seed}"] = score(layer,held,held_x)
            row["randomized"] = fit(layer,r,r_plan,torch.optim.AdamW(layer.parameters(),lr=1e-4,weight_decay=.01))
            predicted[f"{arm}_R_{seed}"] = score(layer,held,held_x)
            receipts[seed][arm] = row
            print(json.dumps({"seed":seed, "arm":arm, **row}),flush=True)
    names = [f"{arm}_{stage}" for stage in ("P","R") for arm in ARMS]
    names.append("r_only_R")
    key = predicted["anchor"].select("feed_id","item_id","target")
    f, i = (key[k].to_numpy() for k in ("feed_id","item_id"))
    for name in names:
        values = [predicted[f"{name}_{seed}"] for seed in SEEDS]
        if any(not value.select(key.columns).equals(key) for value in values):
            raise ValueError("Held prediction keys differ across arms")
        avg = np.stack([ordinal(f,i,value["score"].to_numpy()) for value in values]).mean(axis=0)
        predicted[name] = key.with_columns(pl.Series("score",avg))
    comparisons = [(f"wide_{stage}",f"repeat_{stage}") for stage in ("P","R")]
    comparisons += [("wide_R","r_only_R"),("wide_R","r02"),("preserve_sid_wide_R","preserve_sid_repeat_R"),
                    ("preserve_sid_wide_R","sid")]
    comparisons += [(f"wide_{stage}_{seed}", f"repeat_{stage}_{seed}") for seed in SEEDS for stage in ("P","R")]
    return {"provenance":provenance, "plans":{seed:plan["audit"] for seed,plan in plans.items()},
            "training":receipts, "validation":evaluate(SimpleNamespace(feeds=reference),predicted,comparisons)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work-dir", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=8)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    write_json(args.output, run(args.work_dir))
