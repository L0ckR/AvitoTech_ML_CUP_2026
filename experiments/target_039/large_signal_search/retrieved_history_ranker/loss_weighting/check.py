"""Replay one real graph optimizer update with the control, unit weights, and the length correction."""
import copy

import numpy as np
import torch

from . import capture
from .. import evaluate as ev, train
from ..collab_input import continue_graph as graph, pair
from ..collab_input.adapter import CollabInput
from ..domain import exploration
from ..muon import make_optimizers
from ..performance_audit import loss_transfer_weights as weights


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    source, source_sha = graph.load_source_graph(42, 128, "cpu")
    args = graph.configure(42, "cpu")
    part = int(graph.schedule()[capture.START])
    shard, block, bank = train.prepare("train", part, train.vectors("train"), "cpu")
    covis = CollabInput(block)
    p = exploration(shard)
    excluded = pair.excluded_buyers()
    eligible = np.flatnonzero(~np.isin(shard.uid, excluded))
    ordered = eligible[np.argsort(shard.size[eligible], kind="stable")]
    subset = ordered[np.linspace(0, len(ordered)-1, 48, dtype="i8")]
    rng = np.random.default_rng(1579 * args.seed + capture.START)
    groups = list(train.optimizer_batches(train.batches(shard, subset, args.microbatch, rng, True)))
    factors, summary = weights.shard_factors(shard.size, p, groups, weights.reference_rates(excluded))
    models, logs = {}, {}
    for name, scale in (("original", None), ("unit", np.ones(len(shard), "f4")), ("weighted", factors)):
        current = copy.deepcopy(source)
        opts = make_optimizers(current)
        norms = []
        step, feeds, loss = train.learn_shard(pair.BoundRanker(current,covis,False), opts, 200, capture.START,
                                               5120, shard, block, bank, p, subset, args,
                                               position_factors=scale, gradient_norms=norms)
        models[name] = current.state_dict()
        logs[name] = dict(step=step, feeds=feeds, click_loss=loss, gradnorms=[float(x) for x in norms])
    for key, tensor in models["original"].items():
        if not torch.equal(tensor, models["unit"][key]):
            raise ValueError(f"Unit weighting changed {key}")
    changed = [k for k, v in models["original"].items() if not torch.equal(v, models["weighted"][k])]
    if not changed or {tuple((s["step"], s["feeds"], s["click_loss"])) for s in logs.values()} != {
            (logs["original"]["step"], 48, logs["original"]["click_loss"])}:
        raise ValueError("Control replay or treatment update failed")
    report = dict(part=part, source_sha=source_sha, logs=logs, unit_weight_tensors_identical=len(models["unit"]),
                  length_weighted_tensors_changed=len(changed), position=summary)
    ev.write_report(capture.HERE/"update-check.json", report)
    print({k:v for k,v in report.items() if k != "position"}, flush=True)


if __name__ == "__main__":
    main()
