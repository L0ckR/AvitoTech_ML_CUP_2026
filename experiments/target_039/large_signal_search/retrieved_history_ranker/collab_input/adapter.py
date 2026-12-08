"""Condition the existing ranker on ten chronological cross-buyer features."""
from dataclasses import replace

import numpy as np
import torch

from .. import inputs
from ..population import features


@torch.no_grad()
def expand_model(source):
    """Start both experimental arms at the same source logits, using fresh optimizers."""
    if tuple(c.file for c in source.config.view.columns) != tuple(inputs.NAMES):
        raise ValueError("Expected the original ranker with the feed competition inputs")
    rows = source.config.view.to_rows()
    rows.extend(dict(file=name, scaling="clip_10") for name in features.NAMES)
    config = replace(source.config, view=inputs.InputView.from_rows(rows))
    previous = source.state_dict()
    model = inputs.Ranker(config).to(source.dense_mean)
    for key, dest in model.state_dict().items():
        original = previous[key]
        if key in ("dense_mlp.0.weight", "wide.weight", "dense_mean", "dense_std"):
            dest.fill_(1. if key == "dense_std" else 0.)
            prefix = dest[..., :source.config.n_dense]
            prefix.copy_(original)
        else:
            dest.copy_(original)
    model.inference_domain = source.inference_domain
    return model.train(source.training)


def check_coordinates(shard):
    """Bind only to the native feed, buyer, timestamp and flat candidate ordering."""
    for name in ("feed", "uid", "timestamp", "offset", "size", "iid"):
        canonical = features.arr(shard.split, shard.part, name)
        if not np.array_equal(canonical, getattr(shard, name)):
            raise ValueError(f"Graph and ranker disagree on {name}, {shard.split}-{shard.part}")


class CollabInput:
    """One shard of graph features, shared by the real-input and zero-input controls."""
    def __init__(self, block):
        shard = block.shard
        check_coordinates(shard)
        path = features.cache_path(shard.split, shard.part)
        if path.exists():
            matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        else:
            # Do not start a persistent all-shard cache during a full-training run.
            matrix = features.compute(shard.split, shard.part).astype(np.float16)
        if matrix.shape != (len(shard.iid), features.DIM) or matrix.dtype != np.float16:
            raise ValueError(f"Invalid graph matrix for {shard.split}-{shard.part}")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite graph matrix for {shard.split}-{shard.part}")
        self.block = block
        self.values = torch.tensor(matrix, device=block.device)

    def convert(self, local_ids, bank, probability=None, *, control=False):
        """Build the normal batch and append the graph rows at its candidate addresses."""
        batch = inputs.convert(self.block, local_ids, bank, probability)
        return self.augment(batch, control=control)

    def augment(self, batch, *, control=False):
        """Append the graph to a normal batch built from this shard."""
        if control:
            graph = batch.inputs.new_zeros((*batch.candidate_mask.shape, features.DIM))
        else:
            graph = self.values[batch.candidate_row].float().clamp_(-10., 10.)
            graph.masked_fill_(~batch.candidate_mask[..., None], 0.)
        return replace(batch, inputs=torch.cat((batch.inputs, graph), dim=-1))
