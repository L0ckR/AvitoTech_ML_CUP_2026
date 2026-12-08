"""Two-stage Meta Unity-inspired masked field reconstruction and matched Avito ranking."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from experiments.target_039.pollen_readout.measure import (
    BATCH, FIT_END, HEADS, NUMERIC, PROFILE, RELATIVE, SEED, TUNE_END, WIDTH,
    FieldHead, batches, checks, listnet, ordinal, paired_statistics, per_feed_ndcg, source,
)
from experiments.target_039.pollen_readout.scale import EPOCHS, MATCHED_UPDATES, held_ranks
from experiments.target_039.terminal_mask.measure import SID

P_ROOT = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/train")
P_COLUMNS = (*NUMERIC, *RELATIVE, *PROFILE)
P_FIT_END = 1789516800
P_WITNESS_START = 1789689600
P_TRAIN = 8192
P_WITNESS = 1024
P_BATCH = 2048
P_EPOCHS = 2
P_NGROUPS = 5
P_VISIBLE = 3
FIELD_NAMES = ("f1-f3", "f4-f5", "relative_f", "profile", "category")
ARMS = (("arithmetic", False), ("pollen", True))


def p_inputs(randomized_users, randomized_min):
    paths = sorted(P_ROOT.glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected the 64 cached production feature shards")
    paths = paths[::4]
    p = pl.scan_parquet(paths)
    user_pool = pl.Series(np.unique(randomized_users[randomized_users > 0])).implode()
    meta = (
        p.select("feed_id", "user_id", "timestamp").unique("feed_id")
        .filter(~pl.col("user_id").is_in(user_pool)).collect()
    )
    if meta["timestamp"].max() >= randomized_min:
        raise ValueError("Production features overlap the randomized timeline")

    def sample(selected, n):
        return selected.sort(pl.col("feed_id").hash(seed=SEED), "feed_id").head(n)

    witness = sample(meta.filter(pl.col("timestamp") >= P_WITNESS_START), P_WITNESS)
    known = witness["user_id"].filter(witness["user_id"] > 0).unique()
    fit = sample(meta.filter((pl.col("timestamp") < P_FIT_END)
                             & ~pl.col("user_id").is_in(known.implode())), P_TRAIN)
    if fit.height != P_TRAIN or witness.height != P_WITNESS:
        raise ValueError("Production sample size changed")
    if (fit["timestamp"].max() >= witness["timestamp"].min()
            or fit.filter(pl.col("user_id").is_in(known.implode())).height):
        raise ValueError("Production witness does not have a disjoint timeline and known users")
    keys = pl.concat([fit.select("feed_id"), witness.select("feed_id")])
    fields = (p.select("feed_id", "item_id", "category_id", *P_COLUMNS)
              .join(keys.lazy(), on="feed_id", how="semi").sort("feed_id", "item_id").collect())
    fit_rows = fields["feed_id"].is_in(fit["feed_id"].implode()).to_numpy()
    x = fields.select(P_COLUMNS).to_numpy().astype(np.float32)
    median = np.nanmedian(np.where(np.isfinite(x[fit_rows]), x[fit_rows], np.nan), axis=0)
    x = np.where(np.isfinite(x), x, median)
    x = np.clip((x-median) / x[fit_rows].std(axis=0).clip(1e-5), -8, 8)
    category = fields["category_id"].to_numpy().astype(np.int64)
    if not np.isfinite(x).all() or category.min() < 0 or category.max() >= 64:
        raise ValueError("Invalid P field groups")
    stats = {
        "shards": [path.name for path in paths],
        "fit_feeds": fit.height, "witness_feeds": witness.height,
        "fit_rows": int(fit_rows.sum()), "witness_rows": int((~fit_rows).sum()),
        "fit_latest": int(fit["timestamp"].max()),
        "witness_earliest": int(witness["timestamp"].min()),
        "witness_latest": int(witness["timestamp"].max()),
    }
    return (torch.from_numpy(x[fit_rows]), torch.from_numpy(category[fit_rows])), (
        torch.from_numpy(x[~fit_rows]), torch.from_numpy(category[~fit_rows])), stats


class MaskedFieldModel(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head
        self.widths = head.widths[:4]
        self.mask_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.position = nn.Parameter(torch.empty(1, P_NGROUPS, WIDTH))
        nn.init.normal_(self.position, std=.02)
        self.decoder = nn.TransformerEncoderLayer(
            d_model=WIDTH, nhead=HEADS, dim_feedforward=WIDTH*2, dropout=0.0, batch_first=True,
        )
        self.recover = nn.ModuleList(nn.Linear(WIDTH, n) for n in (*self.widths, 64))

    def forward(self, fields, categories, keep):
        parts = fields.split(self.widths, dim=1)
        tokens = [layer(x) for layer, x in zip(self.head.encoders[:4], parts, strict=True)]
        tokens = torch.stack([*tokens, self.head.category(categories)], dim=1)
        index = keep[..., None].expand(-1, -1, WIDTH)
        visible = self.head.blocks(tokens.gather(1, index))
        decoded = self.mask_token.expand(len(fields), P_NGROUPS, -1).scatter(1, index, visible)
        decoded = self.decoder(decoded + self.position)
        mu = torch.stack([
            (predict(decoded[:, j]) - truth).square().mean(dim=1)
            for j, (predict, truth) in enumerate(zip(self.recover[:4], parts, strict=True))
        ], dim=1)
        category_logits = self.recover[-1](decoded[:, -1])
        ce = F.cross_entropy(category_logits, categories, reduction="none")
        return torch.cat((mu, ce[:, None]), dim=1), category_logits


def masks(count, rng):
    keep = torch.rand((count, P_NGROUPS), generator=rng).argsort(dim=1)[:, :P_VISIBLE]
    masked = torch.ones((count, P_NGROUPS), dtype=torch.bool).scatter_(1, keep, False)
    return keep, masked


def p_batches(rows):
    return np.array_split(rows, (len(rows) + P_BATCH - 1) // P_BATCH)


def check_mask_blindness(model):
    with torch.no_grad():
        x = torch.zeros((1, sum(model.widths)))
        y = torch.tensor([3])
        keep = torch.tensor([[1, 2, 3]])
        shifted = x.clone()
        shifted[0, :model.widths[0]] = 7
        # Here the category and first numeric field are both hidden.
        a = model(x, y, keep)
        b = model(shifted, torch.tensor([14]), keep)
        torch.testing.assert_close(a[1], b[1], atol=0, rtol=0)
        torch.testing.assert_close(a[0][:, 1:4], b[0][:, 1:4], atol=0, rtol=0)


@torch.inference_mode()
def witness_mae(model, witness, anchor_mean, anchor_prob):
    model.eval()
    x, y = witness
    mask_rng = torch.Generator().manual_seed(SEED + 300)
    count = np.zeros(P_NGROUPS, dtype=np.int64)
    errors = np.zeros(P_NGROUPS, dtype=np.float64)
    baseline = np.zeros(P_NGROUPS, dtype=np.float64)
    category_correct = 0
    for rows in p_batches(np.arange(len(x))):
        keep, hidden = masks(len(rows), mask_rng)
        error, category = model(x[rows], y[rows], keep)
        fields = (x[rows] - anchor_mean).square().split(model.widths, dim=1)
        constant = torch.column_stack([*(z.mean(dim=1) for z in fields), -anchor_prob[y[rows]].log()])
        count += hidden.sum(dim=0).numpy()
        errors += (error * hidden).sum(dim=0, dtype=torch.float64).numpy()
        baseline += (constant * hidden).sum(dim=0, dtype=torch.float64).numpy()
        category_correct += int(((category.argmax(dim=1) == y[rows]) & hidden[:, -1]).sum())
    return {
        "masked_by_group": dict(zip(FIELD_NAMES, count.tolist(), strict=True)),
        "loss_by_group": dict(zip(FIELD_NAMES, (errors/count).tolist(), strict=True)),
        "constant_loss_by_group": dict(zip(FIELD_NAMES, (baseline/count).tolist(), strict=True)),
        "macro_loss": float((errors/count).mean()),
        "constant_macro_loss": float((baseline/count).mean()),
        "category_accuracy": category_correct / int(count[-1]),
    }


def pretrain(head, training, witness):
    torch.manual_seed(SEED + 50)
    model = MaskedFieldModel(head)
    check_mask_blindness(model)
    x, y = training
    anchor_mean = x.mean(dim=0)
    anchor_prob = torch.bincount(y, minlength=64).float() + 1
    anchor_prob = anchor_prob / anchor_prob.sum()
    initial = witness_mae(model, witness, anchor_mean, anchor_prob)
    row_rng = np.random.default_rng(SEED + 128)
    mask_rng = torch.Generator().manual_seed(SEED + 129)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    progress = []
    step = 0
    for _ in range(P_EPOCHS):
        losses = []
        model.train()
        for rows in p_batches(row_rng.permutation(len(x))):
            keep, hidden = masks(len(rows), mask_rng)
            error, _ = model(x[rows], y[rows], keep)
            loss = (error * hidden).sum() / (len(rows)*(P_NGROUPS - P_VISIBLE))
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite masked recovery objective")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            step += 1
        progress.append(float(np.mean(losses)))
    final = witness_mae(model, witness, anchor_mean, anchor_prob)
    if final["macro_loss"] >= min(initial["macro_loss"], final["constant_macro_loss"]):
        raise ValueError("Masked objective failed held-production reconstruction")
    if torch.count_nonzero(head.output.weight) or torch.count_nonzero(head.output.bias):
        raise ValueError("Pretraining changed the ranking readout")
    return {"initial_witness": initial, "final_witness": final,
            "updates": step, "epoch_losses": progress}


def paired_delta(a, b, clusters, take, short):
    residual = a-b
    return {
        **paired_statistics(residual[take], clusters[take]),
        "short_delta": float(residual[short].mean()),
        "order_oracle": float(np.maximum(residual[take],0).mean()),
    }


def rank_experiment(data, training, witness):
    x, category, anchor, y, original, feed, item, widths, ids, starts, sizes, users, times = data
    hold = times > FIT_END
    eligible = np.flatnonzero(~hold & ((users<=0) | ~np.isin(users, users[hold & (users>0)])))
    held = np.flatnonzero(hold)
    keep = np.repeat(hold, sizes)
    if (len(eligible),len(held),int(keep.sum())) != (7533,6880,662210):
        raise ValueError("Unexpected user-disjoint R split dimensions")
    rng = np.random.default_rng(SEED)
    schedule = [rng.permutation(eligible) for _ in range(EPOCHS)]
    total_steps = EPOCHS * ((len(eligible)+BATCH-1)//BATCH)
    checkpoints = (MATCHED_UPDATES,total_steps)
    features, categories, base, target = map(torch.from_numpy,(x,category,anchor,y.astype(np.float32)))
    rankings = {step: {} for step in checkpoints}
    audit = {}
    for name, geometric in ARMS:
        for do_pretrain in (False, True):
            arm = f"{name}_{'mae' if do_pretrain else 'scratch'}"
            before = time.monotonic()
            torch.manual_seed(SEED)
            model = FieldHead(widths, geometric)
            ssl = pretrain(model, training, witness) if do_pretrain else None
            if ssl:
                print(json.dumps({"arm":arm,"pretrain":ssl["final_witness"]["macro_loss"],
                                  "epochs":P_EPOCHS}), flush=True)
            opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
            step, candidate_exposures = 0, 0
            losses = []
            for order in schedule:
                messages = []
                for rows, group, count in batches(order,starts,sizes):
                    model.train()
                    scores = base[rows]+model(features[rows],categories[rows])
                    loss = listnet(scores,target[rows],torch.from_numpy(group),count)
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Nonfinite ranking objective")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    opt.step()
                    messages.append(float(loss.detach()))
                    step += 1
                    candidate_exposures += len(rows)
                    if step in checkpoints:
                        rank = held_ranks(model,features,categories,base,held,starts,sizes,feed[keep],item[keep])
                        rankings[step][arm] = rank
                        print(json.dumps({"arm":arm,"r_updates":step,"elapsed":time.monotonic()-before}),
                              flush=True)
                losses.append(float(np.mean(messages)))
            audit[arm] = {"parameters":sum(p.numel() for p in model.parameters()),
                          "p_reconstruction":ssl,"r_epoch_losses":losses,"r_candidate_exposures":candidate_exposures}
    if {h["parameters"] for h in audit.values()} != {6145}:
        raise ValueError("Ranking capacity differs between paired arms")

    val = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(ids[hold], val["feed_id"].to_numpy())
    actual = per_feed_ndcg(feed[keep],y[keep],original[keep])[1]
    np.testing.assert_allclose(actual,val["r02"].to_numpy(),atol=1e-12,rtol=0)
    mid = (sizes[hold]>=51)&(sizes[hold]<=119)
    incumbent = np.where(mid,val["deployment_behavioral"].to_numpy(),actual)
    clusters = np.where(users[hold]>0,users[hold],-ids[hold].astype(np.int64)-1)
    early = times[hold]<=TUNE_END
    comparisons = (
        ("pollen_mae","pollen_scratch"), ("arithmetic_mae","arithmetic_scratch"),
        ("pollen_mae","arithmetic_mae"), ("pollen_mae","r02"),
        ("sid_pollen_mae","sid_pollen_scratch"), ("sid_arithmetic_mae","sid_arithmetic_scratch"),
        ("sid_pollen_mae","sid_arithmetic_mae"),
        ("sid_pollen_mae","incumbent"), ("sid_arithmetic_mae","incumbent"),
    )
    notes = {}
    for step, records in rankings.items():
        metric = {"r02":actual,"incumbent":incumbent}
        top = {}
        for arm, ranks in records.items():
            metric[arm] = per_feed_ndcg(feed[keep],y[keep],ranks)[1]
            blend = ordinal(feed[keep],item[keep],3*original[keep]+ranks)
            metric[f"sid_{arm}"] = np.where(mid,incumbent,per_feed_ndcg(feed[keep],y[keep],blend)[1])
            bound = np.repeat(sizes[hold],sizes[hold])
            cut = np.r_[0,np.cumsum(sizes[hold])[:-1]]
            top[arm] = np.add.reduceat(((ranks==bound)&(original[keep]!=bound)).astype(np.int8),cut)>0
        notes[str(step)] = {}
        for wave, take in (("early",early),("late",~early)):
            short = take & (sizes[hold]<=50)
            notes[str(step)][wave] = {
                "feeds": int(take.sum()),
                "ndcg": {k:float(values[take].mean()) for k,values in metric.items()},
                "top1_changed": {k:int(values[take].sum()) for k,values in top.items()},
                "paired": {f"{a}_vs_{b}":paired_delta(metric[a],metric[b],clusters,take,short)
                           for a,b in comparisons},
            }
    return {"eligible_r_fit":len(eligible),"r_epochs":EPOCHS,"r_steps":total_steps,
            "seed":SEED,"arms":audit,"checkpoints":notes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--threads",type=int,default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    checks()
    data = source("linear")
    training, witness, production = p_inputs(data[-2], int(data[-1].min()))
    print(json.dumps(production),flush=True)
    result = rank_experiment(data,training,witness)
    result["production"] = production
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
