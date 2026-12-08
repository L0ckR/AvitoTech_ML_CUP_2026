"""Matched auxiliary vs category-preserving negative control on randomized fit feeds."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from ..aligned_history import train as training
from .objective import HistoryObjective


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    val = training.combined_validation(args.raw, args.output)
    bank = torch.tensor(training.vectors(args.raw, "val"), device=args.device)
    block = training.GPUBlock(val, args.device)
    held = val.uid[val.timestamp > training.FIT_END]
    ids = np.flatnonzero((val.timestamp <= training.FIT_END) & ~np.isin(val.uid, held[held>0]))
    if len(ids) != 7533:
        raise ValueError("Wrong randomized fit roster")
    logs = []
    for arm in ["shuffled","next"]:
        torch.manual_seed(args.seed)
        model = training.new_model().to(args.device)
        model.aux_history = HistoryObjective(model.config.d_model).to(args.device)
        if arm == "shuffled":
            stats = training.moments(model, val, block, bank, ids, args)
        training.apply_statistics(model, *stats)
        opts = training.make_optimizers(model)
        for epoch in range(args.epochs):
            torch.manual_seed(args.seed*777 + epoch)
            sampler = torch.Generator(device=args.device).manual_seed(args.seed*91 + epoch)
            rng = np.random.default_rng(args.seed + epoch)
            loss_totals = torch.zeros(2, device=args.device)
            for group in training.optimizer_batches(training.budgeted_batches(val, ids, args.microbatch, rng, True)):
                batch_size = sum(map(len, group))
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                    for g in opt.param_groups:
                        g["lr"] = 0.0007 * (.25 + .75 * (1 + np.cos(np.pi*epoch/args.epochs)) / 2)
                for take in group:
                    b = training.convert(block, take, bank)
                    dense = model.dense_features(b)
                    with torch.autocast(args.device, dtype=torch.bfloat16):
                        logits = model(b, dense)
                        aux = model.aux_history(model,b,sampler,arm=="shuffled")
                    lprob = logits.float().masked_fill(~b.candidate_mask,-1e4).log_softmax(1)
                    click = -(b.target * lprob).sum(1) / b.target.sum(1).clamp_min(1)
                    (click.sum()/batch_size + args.weight*aux*len(take)/batch_size).backward()
                    loss_totals += torch.stack((click.detach().sum(),aux.detach()*len(take)))
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                for opt in opts:
                    opt.step()
            record = dict(arm=arm,epoch=epoch+1,losses=(loss_totals/len(ids)).tolist())
            logs.append(record)
            print(json.dumps(record), flush=True)
        result = training.predict(model, val, block, bank, args)
        result.write_parquet(args.output/f"{arm}-val.parquet")
        torch.save(model.state_dict(),args.output/f"{arm}.pt")
    training.write_json(args.output/"progress.json",dict(epochs=args.epochs,seed=args.seed,
                        aux_weight=args.weight,training_feeds=len(ids),records=logs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=93)
    p.add_argument("--weight",type=float,default=.1)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--microbatch",type=int,default=48)
    p.add_argument("--device",default="cuda")
    main(p.parse_args())
