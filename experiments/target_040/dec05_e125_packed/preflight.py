"""Verify loss, full-network gradients and update parity on real slates with uneven microbatches."""

import copy
from pathlib import Path
import numpy as np
import torch
from ..dec04_neural.archive_model import ArchiveRanker
from ..dec05_e125_parity.archive import archive
from .panel import OUT, SEED, cropped, json_out, load_pack
from .train import backward, losses, micro, schedules, state_hash


def gradient(model):
    return torch.cat(
        [
            p.grad.flatten().to(torch.float64)
            for p in model.parameters()
            if p.grad is not None
        ]
    )


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    data = load_pack(torch.device("cpu"))
    n = data.feed_sizes
    bounded = cropped(data, np.load(OUT / "cap-0.npy", mmap_mode="r"))
    ix = np.r_[
        np.flatnonzero((n >= 50) & (n <= 80))[:5],
        np.flatnonzero((n >= 100) & (n <= 200))[:4],
        np.flatnonzero(n > 200)[:2],
    ]
    pieces = [ix[:2], ix[2:6], ix[6:]]
    mod = ArchiveRanker().eval()
    baseline = copy.deepcopy(mod)
    treatment = copy.deepcopy(mod)
    _, nn, _, _ = archive()
    b = bounded.gather(ix, with_positions=True)
    with torch.inference_mode():
        pred, position = baseline(b, with_aux=True)
        reference = nn.loss_softmax(
            pred, b.target, ~b.candidate_mask
        ) + 0.3 * nn.loss_pos(position, b.position, ~b.candidate_mask)
        real = losses(baseline, b).mean()
    if abs(float(real - reference)) > 3e-6:
        raise ValueError("Different archive objective")
    full = backward(baseline, bounded, ix, [ix])
    split = backward(treatment, bounded, ix, pieces)
    a, z = gradient(baseline), gradient(treatment)
    rel = float(torch.linalg.vector_norm(a - z) / torch.linalg.vector_norm(a))
    if rel > 1e-4 or abs(float(full - split)) > 2e-6:
        raise ValueError(f"Gradient accumulation error {rel} {full} {split}")
    opts = [
        torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=0.0001)
        for m in (baseline, treatment)
    ]
    for m, o in zip((baseline, treatment), opts, strict=True):
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o.step()
        o.zero_grad(set_to_none=True)
    with torch.inference_mode():
        logit_gap = float((baseline(b) - treatment(b))[b.candidate_mask].abs().max())
    if logit_gap > 5e-5:
        raise ValueError(f"AdamW update diverged: {logit_gap}")
    # Independent production-style update with dropout enabled; the same set of trainable layers receives gradients.
    training = copy.deepcopy(mod).train()
    opt = torch.optim.AdamW(training.parameters(), lr=0.0001, weight_decay=0.0001)
    for it in range(2):
        opt.zero_grad(set_to_none=True)
        objective = backward(training, bounded, ix, pieces)
        finite = torch.nn.utils.clip_grad_norm_(training.parameters(), 1.0)
        if not torch.isfinite(finite):
            raise ValueError("Nonfinite gradient")
        learned = {
            name: float(p.grad.norm())
            for name, p in training.named_parameters()
            if name
            in (
                "ranker.sim.proj.0.weight",
                "ranker.cand.0.weight",
                "ranker.pos_head.3.weight",
                "ranker.head.4.weight",
            )
        }
        if len(learned) != 4 or min(learned.values()) <= 0:
            raise ValueError(f"Missing expected trainable features {learned}")
        opt.step()
    plans = schedules(n, nn)
    report = dict(
        cpu_only=not torch.cuda.is_initialized(),
        real_slates=len(ix),
        candidates_after=int(bounded.feed_sizes[ix].sum()),
        subbatch_feeds=list(map(len, pieces)),
        init_sha256=state_hash(mod),
        dropout_off_for_math_check=True,
        direct_archive_loss=float(reference),
        full_loss=float(full),
        accumulated_loss=float(split),
        gradient_relative_l2=rel,
        shared_adamw_step_max_logit_diff=logit_gap,
        second_dropout_enabled_update_loss=float(objective),
        nonzero_gradient_probes=learned,
        optimizer_updates={k: list(map(len, v)) for k, v in plans.items()},
        physical_chunks_per_first_epoch={
            k: int(sum(len(list(micro(g, bounded.feed_sizes))) for g in v[0]))
            for k, v in plans.items()
        },
    )
    for dest in (OUT / "preflight.json", Path(__file__).with_name("preflight.json")):
        json_out(dest, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
