"""Continue production training with matched arms on a fixed subset of complete feeds."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neural_model import HistoryRanker, ranking_loss
from neural_stream import ProductionStream
from neural_train import amp_dtype
from neural_prepare import write_json

ABSOLUTE_BOUNDS = [0, 2, 4, 9, 19, 39, 79, 159]


def tail_offsets(position, padding, weights):
    maximum = position.masked_fill(padding, -1).amax(dim=1, keepdim=True)
    distance = (maximum - position).clamp(0, 4)
    table = torch.cat((weights, weights.new_zeros(1)))
    return table[distance].masked_fill(padding, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main-root", "raw", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=["control", "tail", "history"], required=True)
    args = parser.parse_args()
    torch.manual_seed(666)
    random.seed(666)
    np.random.seed(666)
    torch.set_num_threads(2)
    src = args.main_root / "seed-666"
    ck = torch.load(src / "pretrained.pt", weights_only=True, map_location="cpu")
    base = json.loads((src / "run.json").read_text())
    if ck["epoch"] != 0 or base["pretraining"]["position_upper_bounds"] != ABSOLUTE_BOUNDS:
        raise ValueError("Expected the original full-train position head and pre-randomization checkpoint")
    dtype = amp_dtype("cuda")
    model = HistoryRanker(**ck["model_params"]).cuda()
    model.load_state_dict(ck["state_dict"])
    stream = ProductionStream(args.raw, history_limit=ck["model_params"]["history_limit"],
        feature_names=ck["feature_names"], normalization=ck["normalization"],
        before_timestamp=json.loads((args.prepared / "preparation.json").read_text())["splits"]["val"]["timestamp_min"],
        batch_size=64, seed=666,
        features=args.prepared / "features/train", prior_table=args.prepared / "priors/item_priors.parquet",
        pin_memory=True)
    if [int(p.name.split("-")[1]) for p in stream.parts] != list(range(4, 512, 8)):
        raise ValueError("Wrong production shard selection")
    if (stream.report["feeds"], stream.report["candidates"]) != (393910, 30867220):
        raise ValueError("Production coverage differs from the official preparation manifest")
    bias = nn.Parameter(torch.tensor(base["pretraining"]["position_bias"], device="cuda"))
    bias_parameters = [bias]
    if args.arm == "tail":
        edge = nn.Parameter(torch.zeros(4, device="cuda"))
        bias_parameters.append(edge)
    optimizer = torch.optim.AdamW([{"params": model.parameters()}, {"params": bias_parameters, "lr": .005}],
                                  lr=.0001, weight_decay=.01)
    bounds = torch.tensor(ABSOLUTE_BOUNDS, device="cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    if args.arm == "history":
        from history_aux import history_aux_loss
    args.output.mkdir(parents=True, exist_ok=False)
    samples, eligible, steps, skipped = 0, 0, 0, 0
    main_sum, aux_sum = 0., 0.
    # Data staging and parameter initialization must never consume the paired model-dropout stream.
    torch.manual_seed(666)
    torch.cuda.manual_seed_all(666)
    initial_rng = hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
    model.train()
    for step, batch_cpu in enumerate(stream.epoch(2), start=1):
        b = {k: v.cuda(non_blocking=True) for k, v in batch_cpu.items()}
        pad, pos = b["candidate_padding"], b["position"]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            score = model(b).float() + bias[torch.bucketize(pos.contiguous(), bounds)]
            if args.arm == "tail":
                score = score + tail_offsets(pos, pad, edge)
            loss = ranking_loss(score, b["target"], pad, "listnet")
            total = loss
            if args.arm == "history":
                # Restore global CPU and current-device CUDA RNG states when leaving the auxiliary branch.
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.cuda.manual_seed(1_000_000 + step)
                    extra, used = history_aux_loss(model, b)
                total = total + .10 * extra
                eligible += used
                aux_sum += float(extra.detach()) * used
        if not torch.isfinite(total):
            raise FloatingPointError(f"Nonfinite production loss at step {step}")
        scale = scaler.get_scale()
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([*model.parameters(), *bias_parameters], 1.)
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < scale)
        n = len(pos)
        main_sum += float(loss.detach()) * n
        samples += n
        steps = step
    if samples != stream.report["feeds"] or (args.arm == "history" and eligible == 0):
        raise ValueError("Incomplete production stage or empty auxiliary supervision")
    state = dict(ck, state_dict=model.state_dict(), epoch=0)
    torch.save(state, args.output / "warm.pt")
    report = {"arm": args.arm, "source_checkpoint_sha256": hashlib.sha256((src/"pretrained.pt").read_bytes()).hexdigest(),
              "initial_rng": initial_rng, "final_rng": hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest(),
              "steps": steps, "skipped_scaler_steps": skipped, "feeds": samples, "counts": stream.last_epoch_counts,
              "listnet": main_sum / samples, "auxiliary_targets": eligible, "auxiliary_loss": aux_sum / max(1, eligible),
              "absolute_bias": bias.detach().tolist(), "tail_bias": edge.detach().tolist() if args.arm == "tail" else None}
    write_json(args.output / "production.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
