"""Verify the warm residual and grouped objective on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import HERE, ROOT, EventLateInteraction, HistoryRanker, from_checkpoint, save_state
from neural_data import FeedData, collate_feeds
from objective import conditional_listnet, experiment_loss, fixed_category_slots

ANCHOR = ROOT / "solution/history-neural-fulltrain-r02/seed-666/pretrained.pt"
RAW = Path("/tmp/avito-model-plan/real_val")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
PRIORS = ROOT / "solution/item_priors.parquet"


def conditional_reference(logits, y, padding, category):
    """Slow explicit reference with no scatter operations or tensorized masks."""
    feeds = []
    for row in range(logits.shape[0]):
        losses = []
        for code in torch.unique(category[row]).tolist():
            if not 0 < code < 128:
                continue
            member = (category[row] == code) & ~padding[row]
            target = y[row, member]
            if not (target.gt(0).any() and target.eq(0).any()):
                continue
            log_probability = F.log_softmax(logits[row, member].double(), dim=0)
            losses.append(-log_probability[target > 0])
        if losses:
            feeds.append(torch.cat(losses).mean())
    return torch.stack(feeds).mean() if feeds else logits.sum().double() * 0


def check_objective():
    rng = torch.Generator().manual_seed(22345)
    max_loss_delta, max_grad_delta = 0.0, 0.0
    shapes = ((1, 0), (1, 1), (8, 19), (7, 211), (5, 388))
    for size in shapes:
        for scale in (0.2, 1.0, 10_000):
            score = (torch.randn(*size, generator=rng) * scale).requires_grad_()
            category = torch.randint(-1, 15, size, generator=rng)
            padding = torch.rand(*size, generator=rng) < 0.2
            y = (torch.rand(*size, generator=rng) < 0.15).float()
            actual = conditional_listnet(score, y, padding, category)
            reference = conditional_reference(score, y, padding, category)
            actual_gradient, = torch.autograd.grad(actual, score, retain_graph=True)
            reference_gradient, = torch.autograd.grad(reference, score)
            torch.testing.assert_close(actual.double(), reference, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(actual_gradient, reference_gradient, atol=1e-7, rtol=1e-6)
            if actual_gradient[padding | (category <= 0)].count_nonzero():
                raise ValueError("Invalid categories or pads contribute conditional gradients")
            max_loss_delta = max(max_loss_delta, float((actual.double() - reference).detach().abs()))
            if score.numel():
                max_grad_delta = max(max_grad_delta, float((actual_gradient - reference_gradient).abs().max()))
    return {
        "tested_shapes": shapes, "logit_scales": [0.2, 1.0, 10_000],
        "max_loss_delta": max_loss_delta, "max_gradient_delta": max_grad_delta,
    }


def check_slots():
    feed = np.array([4, 1, 1, 1, 1, 4, 4])
    item = np.array([3, 2, 3, 1, 8, 1, 2])
    category = np.array([5, 0, 8, 8, 9, 5, 9])
    baseline = np.array([3, 3, 4, 1, 2, 1, 2], dtype=np.float32)
    scores = np.array([0.1, 4.0, 0.0, 0.3, 4.0, 1.0, 2.0])
    changed = fixed_category_slots(feed, item, category, baseline, scores)
    np.testing.assert_array_equal(changed, np.array([1, 3, 1, 4, 2, 3, 2]))
    np.testing.assert_array_equal(
        category[np.lexsort((item, -baseline, feed))],
        category[np.lexsort((item, -changed, feed))],
    )


def synthetic_batch(dimension, candidates, history):
    rng = torch.Generator().manual_seed(303)
    return {
        "candidate_embeddings": torch.randn(2, candidates, dimension, generator=rng),
        "history_embeddings": torch.randn(2, history, dimension, generator=rng),
        "candidate_category": torch.randint(0, 8, (2, candidates), generator=rng),
        "history_category": torch.randint(0, 8, (2, history), generator=rng),
        "history_type": torch.randint(0, 12, (2, history), generator=rng),
        "history_source": torch.randint(0, 10, (2, history), generator=rng),
        "candidate_padding": torch.zeros(2, candidates, dtype=torch.bool),
        "history_padding": torch.zeros(2, history, dtype=torch.bool),
    }


def check_shapes():
    # Non-divisible embedding dimension, empty and missing context, nonaligned candidate chunks.
    for dimension, candidates, history in ((17, 0, 0), (17, 1, 0), (17, 1, 1), (17, 9, 9), (17, 39, 193)):
        model = EventLateInteraction(dimension, candidate_chunk=8).eval()
        torch.nn.init.ones_(model.head[-1].weight)
        torch.nn.init.ones_(model.head[-1].bias)
        batch = synthetic_batch(dimension, candidates, history)
        batch["history_padding"][0] = True
        if candidates:
            batch["candidate_padding"][1, -1] = True
        with torch.inference_mode():
            small = model(batch)
            model.candidate_chunk = 128
            large = model(batch)
        if small.shape != (2, candidates) or not torch.isfinite(small).all():
            raise ValueError("Invalid rectangular or zero-width branch")
        torch.testing.assert_close(small, large, atol=1e-5, rtol=1e-6)
        assert small[0].count_nonzero() == 0
        assert small[1, -1] == 0 if candidates else True
        if candidates > 1 and history:
            assert small[1, :-1].count_nonzero() > 0


def load_real(anchor):
    data = FeedData(
        RAW, features=FEATURES, prior_table=PRIORS, feature_names=anchor["feature_names"],
        history_limit=anchor["model_params"]["history_limit"],
    )
    data.set_normalization(anchor["normalization"])
    candidates = np.diff(data.offsets)
    history = np.diff(data.history_offsets)
    eligible = np.flatnonzero((candidates >= 20) & (candidates <= 150))
    order = eligible[np.argsort(history[eligible], kind="stable")]
    chosen = order[np.linspace(0, len(order) - 1, 8, dtype=int)]
    return collate_feeds([data[i] for i in chosen]), data.feeds[chosen]["feed_id"].to_list()


def check_real(anchor):
    batch, ids = load_real(anchor)
    original = HistoryRanker(**anchor["model_params"]).eval()
    original.load_state_dict(anchor["state_dict"])
    proposed = from_checkpoint(anchor).eval()
    with torch.inference_mode():
        baseline = original(batch)
        warmed = proposed(batch)
    torch.testing.assert_close(warmed, baseline, atol=0, rtol=0)
    proposed.train()
    torch.manual_seed(66066)
    optimizer = torch.optim.AdamW(proposed.parameters(), lr=0.0001)

    def backwards():
        score = proposed(batch)
        loss = experiment_loss(score, batch["target"], batch["candidate_padding"], batch["candidate_category"], "conditional")
        if not torch.isfinite(loss):
            raise FloatingPointError("Real-batch test loss is not finite")
        loss.backward()
        if not all(parameter.grad is None or parameter.grad.isfinite().all() for parameter in proposed.parameters()):
            raise FloatingPointError("Real-batch test has nonfinite gradients")
        return float(loss.detach())

    first = backwards()
    output_gradient = float(proposed.interaction.head[-1].weight.grad.norm())
    core_gradient = float(proposed.item.weight.grad.norm())
    if not output_gradient > 0 or not core_gradient > 0:
        raise ValueError("The first step must move both the original model and the new score head")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    second = backwards()
    projections = {
        name: float(getattr(proposed.interaction, name).weight.grad.norm())
        for name in ("query", "key", "value")
    }
    if not all(norm > 0 for norm in projections.values()):
        raise ValueError("All learned projections must have gradients after updating the residual head")
    state = save_state(anchor, proposed)
    replay = from_checkpoint(state).eval()
    proposed.eval()
    with torch.inference_mode():
        after, reproduced = proposed(batch), replay(batch)
    torch.testing.assert_close(after, reproduced, atol=0, rtol=0)
    missing = ~((~batch["history_padding"]) & batch["history_embeddings"].ne(0).any(-1)).any(-1)
    with torch.inference_mode():
        correction = proposed.interaction(batch)
    if correction[missing].count_nonzero() or (after - baseline).abs().max() == 0:
        raise ValueError("Invalid missing-history mask or inactive learned model")
    return {
        "feeds": ids, "candidate_rows": int((~batch["candidate_padding"]).sum()),
        "history_sizes": (~batch["history_padding"]).sum(-1).tolist(),
        "max_initial_eval_logit_delta": float((warmed - baseline).abs().max()),
        "candidate_ranks_equal": True,
        "trained_checkpoint_replay_equal": True,
        "first_step_original_item_gradient": core_gradient,
        "first_step_residual_head_gradient": output_gradient,
        "second_step_projection_gradients": projections,
        "two_training_losses": [first, second],
        "extra_parameter_count": sum(p.numel() for p in proposed.interaction.parameters()),
        "zero_correction_for_feeds_without_valid_history": int(missing.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, default=ANCHOR)
    parser.add_argument("--output", type=Path, default=HERE / "verification.json")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    check_shapes()
    check_slots()
    anchor = torch.load(args.anchor, weights_only=True, map_location="cpu")
    result = {
        "anchor_sha256": hashlib.sha256(args.anchor.read_bytes()).hexdigest(),
        "conditional_loss_numerical_replay": check_objective(),
        "fixed_category_slot_check": "passed",
        "variable_width_missing_context_check": "passed",
        "real_batch": check_real(anchor),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
