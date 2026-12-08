"""Verify the adapter, row identities, warm start and a learning step on real train data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .adapter import CollabInput, expand_model
from .. import inputs, train
from ..history import load_shard
from ..population import features


def main():
    torch.set_num_threads(1)
    torch.manual_seed(101)
    part = 0
    shard = load_shard("train", part)
    block = train.GPUBlock(shard, "cpu")
    adapter = CollabInput(block)
    # FP16 is the existing graph cache's precision, used also for uncached shards.
    reference = features.compute("train", part).astype(np.float16)
    np.testing.assert_array_equal(adapter.values.numpy(), reference)
    source_bank = train.vectors("train")
    # The check reads just the selected candidate and history rows of the int8 table.
    # The official data file is a raw contiguous mapping, normally with offset zero.
    if source_bank.offset or not source_bank.flags.c_contiguous or source_bank.dtype != np.int8:
        raise RuntimeError("Unexpected source vector file layout")
    bank = torch.from_file(str(source_bank.filename), shared=False, size=source_bank.size,
                           dtype=torch.int8).reshape(source_bank.shape)
    p = np.linspace(0, 1, len(shard), dtype=np.float32)
    base = inputs.new_model().eval()
    train.restore_weights(base, "full-retrieval-muon42", 16, "cpu")
    extended = expand_model(base)
    fresh = expand_model(base)
    stats = {"split": "train", "part": part, "feeds": len(shard), "rows": len(shard.iid),
             "full_matrix_equal_after_fp16": True, "dtype_on_device": str(adapter.values.dtype),
             "source_checkpoint": "full-retrieval-muon42/16.pt", "batch_feeds": 0, "batch_candidates": 0,
             "candidate_rows_with_any_covisit": int(np.count_nonzero(reference[:, -1])),
             "padded_slots": 0, "max_score_abs_diff_against_source": 0.}
    seen = hashlib.sha256()
    for ids in np.array_split(np.random.default_rng(4729).choice(len(shard), 24, replace=False), 6):
        original = inputs.convert(block, ids, bank, p)
        real = adapter.convert(ids, bank, p)
        control = adapter.convert(ids, bank, p, control=True)
        visible = real.candidate_mask
        addresses = np.concatenate([np.arange(shard.offset[j], shard.offset[j+1]) for j in ids])
        np.testing.assert_array_equal(real.candidate_row[visible].numpy(), addresses)
        seen.update(np.column_stack((np.repeat(shard.feed[ids], shard.size[ids]), shard.iid[addresses]))
                    .astype("<i4").tobytes())
        torch.testing.assert_close(real.inputs[visible][:, -features.DIM:],
                                   torch.from_numpy(reference[addresses]).float().clamp(-10, 10), rtol=0, atol=0)
        assert not real.inputs[~visible][:, -features.DIM:].any()
        assert not control.inputs[..., -features.DIM:].any()
        with torch.no_grad():
            d = base.dense_features(original)
            d2 = extended.dense_features(real)
            assert torch.equal(d, d2[..., :d.shape[-1]])
            baseline = base(original, d)[visible]
            logits = extended(real, d2)[visible]
            zero = fresh(control)[visible]
            torch.testing.assert_close(logits, baseline, rtol=1e-5, atol=3e-6)
            torch.testing.assert_close(logits, zero, rtol=0, atol=0)
        stats["max_score_abs_diff_against_source"] = max(stats["max_score_abs_diff_against_source"],
                                                         float((logits-baseline).abs().max()))
        stats["batch_feeds"] += len(ids)
        stats["batch_candidates"] += len(addresses)
        stats["padded_slots"] += int((~visible).sum())
    # Demonstrate that real supervised losses propagate to the new columns. Training
    # the last batch here is isolated in RAM; neither checkpoint is written.
    for model, batch in ((extended, real), (fresh, control)):
        model.eval()
        loss, _ = train.train_loss(model, batch, .5)
        (loss / len(batch.feed_index)).backward()
    gradient = extended.wide.weight.grad[0, -features.DIM:]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert torch.count_nonzero(fresh.wide.weight.grad[0, -features.DIM:]) == 0
    assert extended.dense_mlp[0].weight.grad[:, -features.DIM:].abs().sum() > 0
    assert torch.count_nonzero(fresh.dense_mlp[0].weight.grad[:, -features.DIM:]) == 0
    opt = torch.optim.AdamW(extended.parameters(), lr=1e-4)
    opt.step()
    stats["batch_keys_sha256"] = seen.hexdigest()
    stats["covisit_wide_gradient_l1"] = float(gradient.abs().sum())
    stats["control_extra_gradient_l1"] = 0.
    stats["extra_nonzero_wide_weights_after_step"] = int(torch.count_nonzero(extended.wide.weight[:, -features.DIM:]))
    stats["raw_features"] = [base.config.n_dense, extended.config.n_dense]
    output = Path(__file__).with_name("checked.json")
    output.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
