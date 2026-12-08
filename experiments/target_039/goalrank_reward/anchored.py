"""Compare group-relative targets with exact NDCG gains anchored to the r02 policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from experiments.target_039.goalrank_reward import measure as pilot

TEMPERATURE = 0.10


def group_targets(rewards, prior_logits, allowed):
    masked_rewards = np.where(allowed, rewards, 0.)
    means = masked_rewards.sum(axis=1) / allowed.sum(axis=1)
    difference = rewards - means[:, None]
    scale = np.sqrt(np.where(allowed, difference**2, 0.).sum(axis=1) / allowed.sum(axis=1))
    informative = scale > 1e-12
    relative = prior_logits.copy()
    relative[informative] = difference[informative] / scale[informative, None]
    anchored = prior_logits + (rewards - rewards[:, :1]) / TEMPERATURE
    probabilities = {
        name: softmax(np.where(allowed, logits, -np.inf), axis=1).astype(np.float32)
        for name, logits in (("relative", relative), ("anchored", anchored))
    }
    prior = softmax(np.where(allowed, prior_logits, -np.inf), axis=1)
    for q in probabilities.values():
        np.testing.assert_allclose(q[~informative], prior[~informative], atol=1e-7, rtol=0)
        np.testing.assert_allclose(q.sum(axis=1), 1., atol=1e-6, rtol=0)
    return probabilities, prior, informative


def run():
    pilot.check_proposal_likelihood()
    raw, meta, (starts, counts), features, width, valid, prefix, anchor, full_rank, order, aux, fit = pilot.load_inputs()
    group, active = pilot.construct_groups(raw, prefix, width, aux)
    users = meta["user_id"].to_numpy()
    known_held_users = users[~fit & (users > 0)]
    training = np.flatnonzero(fit & ((users <= 0) | ~np.isin(users, known_held_users)))
    if len(training) != 7533:
        raise ValueError("Unexpected size of available fit")
    y = raw["target"].to_numpy()
    rewards = pilot.proposal_rewards(y, training, starts, counts, prefix, width, order, group)
    with torch.inference_mode():
        baseline = pilot.proposal_log_probability(*(torch.from_numpy(a[training]) for a in
                                                    (anchor, group, valid, active))).numpy().astype(np.float64)
    targets, prior, informative = group_targets(rewards, baseline, active[training])
    x = features[training][valid[training]]
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32).clip(1e-5)
    features = ((features - mean) / scale).clip(-10.0, 10.0)
    labels = np.zeros(valid.shape, dtype=np.float32)
    labels[training] = y[prefix[training]].astype(np.float32) * valid[training]
    held, held_rows = np.flatnonzero(~fit), np.repeat(~fit, counts)
    scores, models = {}, {}
    for name, q in targets.items():
        model, training_report = pilot.fit_head("goalrank", features, anchor, labels, valid, group, active,
                                                training, q, q)
        chosen = pilot.infer(model, features, anchor, valid, group, active, held)
        actions = group[held, chosen]
        ranking = full_rank.copy()
        for action, index in zip(actions, held, strict=True):
            rows = prefix[index, :width[index]]
            ranking[rows[action[:len(rows)]]] = full_rank[rows]
        scores[name] = ranking[held_rows]
        models[name] = {**training_report, "top1_changed": int((actions[:, 0] != 0).sum()),
                        "nonidentity": int((chosen != 0).sum())}
    comparisons = (("anchored", "relative"), ("anchored", "r02"), ("relative", "r02"),
                   ("sid_anchored", "sid_relative"), ("sid_anchored", "incumbent"))
    _, validation = pilot.assess(raw, meta, fit, counts, full_rank, scores, comparisons)
    return {"temperature": TEMPERATURE, "train_feeds": len(training), "rewards_differ": int(informative.sum()),
            "mean_prior_identity_probability": float(prior[:, 0].mean()),
            "mean_target_identity_probability": {name: float(q[:, 0].mean()) for name, q in targets.items()},
            "models": models, "validation": validation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
