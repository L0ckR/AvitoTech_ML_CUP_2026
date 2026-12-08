"""Adapt the prediction heads of the three released production-only r02 checkpoints."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import ranking_metrics
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_prepare import prepare_features
from experiments.target_040.validation import ARCHIVE, FIT_END, TUNE_END
from experiments.neural_fulltrain_20261117.compare import ordinal, per_feed_ndcg, paired_bootstrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CKPT = ROOT / "solution/history-neural-fulltrain-r02"
SEEDS = (42, 666, 2026)
ARMS = ("pretrained", "adam", "sam")


class Adapter(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.frozen = copy.deepcopy(head[4]).requires_grad_(False)
        self.down = nn.Linear(self.frozen.in_features, 8, bias=False)
        self.up = nn.Linear(8, self.frozen.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.output = copy.deepcopy(head[-1])

    def forward(self, hidden):
        return self.output(F.gelu(self.frozen(hidden) + self.up(self.down(hidden)))).squeeze(-1)


@torch.inference_mode()
def extract(model, data):
    hidden = np.empty((int(data.offsets[-1]), model.head[4].in_features), dtype="f2")
    prediction = np.full(len(hidden), np.nan, dtype="f4")
    acts = []
    handle = model.head[2].register_forward_hook(lambda _m, _args, output: acts.append(output))
    model.eval()
    # Similar slate lengths reduce quadratic padding in transformer inference.
    ids = np.argsort(np.diff(data.offsets), kind="stable")
    try:
        for start in range(0, len(ids), 12):
            selected = ids[start:start + 12]
            batch = {k:v.cuda() for k,v in collate_feeds([data[int(j)] for j in selected]).items()}
            scores = model(batch)
            live = ~batch["candidate_padding"]
            rows = np.concatenate([np.arange(data.offsets[j], data.offsets[j+1]) for j in selected])
            hidden[rows] = acts.pop()[live].half().cpu().numpy()
            prediction[rows] = scores[live].cpu().numpy()
    finally:
        handle.remove()
    if not np.isfinite(hidden).all() or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite frozen features")
    return torch.from_numpy(hidden).cuda(), prediction


def batches(fit, sizes, epoch):
    # Group similar lengths locally, with fresh random blocks each epoch.
    rng = np.random.default_rng(812041 + epoch)
    shuffled = rng.permutation(fit)
    pieces = []
    for start in range(0, len(shuffled), 512):
        block = shuffled[start:start+512]
        block = block[np.argsort(sizes[block], kind="stable")]
        pieces.extend(np.array_split(block, (len(block) + 63) // 64))
    rng.shuffle(pieces)
    return pieces


def fit_head(head, hidden, data, fit, seed, arm):
    torch.manual_seed(seed)
    model = Adapter(head).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=.01)
    target = data.targets.cuda()
    sizes = np.diff(data.offsets)
    curves = []
    for epoch in range(4):
        total = 0.
        opt.param_groups[0]["lr"] = [.001, .00085, .00055, .00025][epoch]
        for ids in batches(fit, sizes, epoch):
            positions = np.arange(sizes[ids].max())[None, :]
            mask = positions >= sizes[ids, None]
            rows = torch.as_tensor(np.where(mask, 0, data.offsets[ids, None] + positions), device="cuda")
            pad = torch.as_tensor(mask, device="cuda")
            # Reuse identical dropped hidden coordinates for the two SAM gradients.
            x = F.dropout(hidden[rows].float(), p=.1, training=True)
            y = target[rows]
            def compute():
                return ranking_loss(model(x), y, pad, "listnet")
            opt.zero_grad(set_to_none=True)
            loss = compute()
            loss.backward()
            if arm == "sam":
                with torch.no_grad():
                    norm = torch.stack([p.grad.norm() for p in params]).norm().clamp_min(1e-12)
                    before = [p.clone() for p in params]
                    for p in params:
                        p.add_(p.grad * (.05 / norm))
                opt.zero_grad(set_to_none=True)
                compute().backward()
                with torch.no_grad():
                    for p, original in zip(params, before, strict=True):
                        p.copy_(original)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(ids)
        curves.append(total / len(fit))
    model.eval()
    with torch.inference_mode():
        forecast = torch.cat([model(x.float()).cpu() for x in hidden.split(32768)]).numpy()
    return forecast, curves, model


def within_feed(scores, offsets):
    # Candidate-wise average of per-seed standardized logits.
    starts, sizes = offsets[:-1], np.diff(offsets)
    centered = scores.astype(float) - np.repeat(np.add.reduceat(scores.astype(float), starts) / sizes, sizes)
    scale = np.sqrt(np.add.reduceat(centered**2, starts) / sizes).clip(1e-6)
    return (centered / np.repeat(scale, sizes)).astype("f4")


def summarize(data, scores, out):
    raw = data.keys.with_columns(pl.Series("target", data.targets.numpy().astype("i1")),
                                 *[pl.Series(k, v) for k,v in scores.items()])
    raw.write_parquet(out / "candidate-validation.parquet")
    external = raw.join(data.feeds, on="feed_id", validate="m:1").filter(pl.col("timestamp") > FIT_END)
    archive = pl.read_parquet(CKPT / "ensemble-validation.parquet").select(
        "feed_id", "item_id", "target", pl.col("score").alias("r02"))
    for key in ("feed_id","item_id","target"):
        archive = archive.with_columns(pl.col(key).cast(external.schema[key]))
    external = external.join(archive, on=["feed_id","item_id","target"], how="left", validate="1:1").sort("feed_id","item_id")
    if external["r02"].null_count() or external.height != len(archive):
        raise ValueError("R02 keys or targets differ")
    f,i = external["feed_id"].to_numpy(), external["item_id"].to_numpy()
    for arm in ARMS:
        rank = ordinal(f,i,external[arm].to_numpy())
        combo = ordinal(f,i,0.25 * rank + 0.75 * external["r02"].to_numpy())
        external = external.with_columns(pl.Series("blend_"+arm, combo))
    ref = pl.read_parquet(ARCHIVE,columns=["feed_id","issued_swa512"])
    report = {}
    for name, frame in [("early", external.filter(pl.col("timestamp")<=TUNE_END)),
                        ("late", external.filter(pl.col("timestamp")>TUNE_END))]:
        f,y = frame["feed_id"].to_numpy(), frame["target"].to_numpy()
        starts = np.r_[0,np.flatnonzero(f[1:]!=f[:-1])+1]
        users = frame["user_id"].to_numpy()[starts].astype("i8")
        users = np.where(users>0, users, -f[starts].astype("i8")-1)
        ids = frame[starts]["feed_id"]
        baseline = pl.DataFrame({"feed_id":ids.cast(ref.schema["feed_id"])}).join(
            ref, on="feed_id", how="left", validate="1:1", maintain_order="left")["issued_swa512"]
        if baseline.null_count():
            raise ValueError("Unmatched SWA512 feed")
        nd = {"issued_swa512":baseline.to_numpy()}
        for arm in ["r02", *ARMS, *["blend_"+v for v in ARMS]]:
            _, nd[arm] = per_feed_ndcg(f,y,frame[arm].to_numpy())
            np.testing.assert_allclose(nd[arm].mean(),ranking_metrics(f,y,frame[arm].to_numpy())["ndcg"],atol=1e-12,rtol=0)
        pairs=[("sam","adam"),("sam","pretrained"),("blend_sam","blend_adam"),
               ("blend_sam","r02"),("blend_sam","issued_swa512")]
        report[name] = dict(feeds=len(ids),metrics={k:float(x.mean()) for k,x in nd.items()},
                            paired={a+"_minus_"+b:paired_bootstrap(nd[a]-nd[b],users,count=2000,seed=20261122)
                                    for a,b in pairs})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT/".cache/target040/raw/competition/val")
    parser.add_argument("--output", type=Path, default=ROOT/".cache/target040/warm_adaptation")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    parts = sorted((args.raw/"impressions").glob("*.parquet"))
    if len(parts) != 64:
        raise ValueError("Expected all 64 validation shards")
    absent = [p for p in parts if not (out/'features'/p.name).exists()]
    if absent:
        prepare_features(args.raw,absent,out/"features")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(2.9 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    scores = {}
    runs = {}
    data = None
    for seed in SEEDS:
        saved = torch.load(CKPT/f"seed-{seed}/pretrained.pt", map_location="cpu", weights_only=True)
        if data is None:
            data = FeedData(args.raw,history_limit=256,features=out/"features",feature_names=saved["feature_names"],
                            prior_table=ROOT/"solution/item_priors.parquet")
        data.set_normalization(saved["normalization"])
        meta = data.feeds
        ts,uid = meta["timestamp"].to_numpy(),meta["user_id"].to_numpy()
        held = ts>FIT_END
        fit = np.flatnonzero(~held & ~((uid>0)&np.isin(uid,uid[held & (uid>0)])))
        if len(fit)!=7533 or len(data.keys)!=1389971:
            raise ValueError("Wrong randomized roster")
        model = HistoryRanker(**saved["model_params"]).cuda()
        model.load_state_dict(saved["state_dict"])
        mark = time.monotonic()
        hidden, before = extract(model,data)
        predictions = {"pretrained":before}
        curves = {}
        for arm in ("adam","sam"):
            predictions[arm],curves[arm],adapter = fit_head(model.head, hidden, data, fit, seed, arm)
            torch.save(adapter.cpu().state_dict(),out/f"{arm}-{seed}.pt")
        for arm,values in predictions.items():
            normed = within_feed(values,data.offsets)
            scores[arm] = scores.get(arm,0.) + normed / len(SEEDS)
        runs[seed] = {"fit_loss":curves, "seconds":round(time.monotonic()-mark,2),
                      "source_sha256":hashlib.sha256((CKPT/f"seed-{seed}/pretrained.pt").read_bytes()).hexdigest()}
        print(f"completed seed {seed}: {runs[seed]}",flush=True)
        del hidden, model, saved
        gc.collect()
        torch.cuda.empty_cache()
    waves = summarize(data,scores,out)
    report = {"fit_feeds":len(fit), "runs":runs, "waves":waves, "peak_cuda_reserved":torch.cuda.max_memory_reserved(),
              "prediction_sha256":hashlib.sha256((out/"candidate-validation.parquet").read_bytes()).hexdigest()}
    (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(waves, indent=2),flush=True)


if __name__ == "__main__":
    main()
