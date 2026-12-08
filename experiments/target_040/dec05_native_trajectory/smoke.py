"""CPU end-to-end shape, row, permutation, zero-initialization, and training-gradient checks."""

import json
from pathlib import Path
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker
from avito_ranker.training.train import TrainingRecipe
from avito_ranker.paths import recipe_dir
from ..dec04_native.train import (
    nuisance,
    source_loss,
    SIZE_EDGES,
    POS_EDGES,
    DIST_EDGES,
)
from .inputs import (
    OUT,
    SEED,
    Sequence,
    read_parent,
    source_panel,
    train_data,
    raw_sequence,
    from_low,
    expand,
    permute,
    attach,
    sha,
    PARENT,
)


def smoke():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    dev = torch.device("cpu")
    parent, cfg, storage = read_parent()
    tab = read_feeds("train")
    candidates, prob, receipt = source_panel(tab)
    sizes = tab["M"].to_numpy()[candidates]
    hist = tab["H"].to_numpy()[candidates]
    ix = np.r_[
        np.flatnonzero(hist == 0)[:2],
        np.flatnonzero((hist > 3) & (sizes > 5) & (sizes < 105))[:8],
    ]
    ix = np.unique(ix)
    ids = candidates[ix]
    probs = prob[ix]
    data = train_data(tab, ids, dev, storage, parent)
    n = data.feed_sizes.astype("i8")
    real = Sequence().to(dev).eval()
    low = raw_sequence(real, data)
    cached = from_low(low, n)
    # Independent scatter check with single-slate exports in a different batch shape.
    one = np.vstack([raw_sequence(real, data, np.array([i])) for i in range(len(n))])
    np.testing.assert_allclose(low, one, atol=2e-5, rtol=3e-5)
    shuffled, moved = permute(
        cached, n, data.candidate_category.numpy(), tab["feed_id"].to_numpy()[ids]
    )
    if moved < 1 or np.array_equal(cached, shuffled):
        raise ValueError("Ineffective category control on real slates")
    base = Ranker(cfg).eval()
    base.load_state_dict(parent["model"])
    extra, view = expand(parent, cfg)
    extra.eval()
    original = data.inputs
    idx = np.arange(len(ids))
    native = cfg.view.n_inputs
    b = data.gather(idx)
    with torch.inference_mode():
        orig = base(b)[b.candidate_mask].numpy()
    errors = {}
    for arm, z in [
        ("control", np.zeros_like(cached)),
        ("shuffled", shuffled),
        ("trajectory", cached),
    ]:
        attach(data, original, view.view, z)
        b = data.gather(idx)
        if b.inputs.shape[-1] != native + 6:
            raise ValueError("Wrong number of native inputs")
        with torch.inference_mode():
            score = extra(b)[b.candidate_mask].numpy()
        errors[arm] = float(np.max(np.abs(score - orig)))
        np.testing.assert_allclose(score, orig, atol=8e-5, rtol=1e-5)
    table, fold = nuisance(tab, {"roster": ids, "prob": probs}, idx)
    edges = [torch.tensor(x, device=dev) for x in (SIZE_EDGES, POS_EDGES, DIST_EDGES)]
    recipe = TrainingRecipe.read(recipe_dir() / "student_wide.toml")
    data.set_domain_mix(probs)
    extra.train()
    opt = torch.optim.AdamW(extra.parameters(), lr=3e-5)
    loss = source_loss(
        extra,
        data.gather(idx, with_positions=True),
        torch.from_numpy(probs),
        recipe,
        torch.from_numpy(table),
        torch.from_numpy(fold).long(),
        edges,
    )
    loss.backward()
    old_raw = 63 + len(cfg.view.raw)
    new_raw = 63 + len(view.view.raw)
    new_indices = np.r_[
        np.arange(old_raw, new_raw),
        np.arange(new_raw + 2 * len(cfg.view.ranked), view.n_dense),
    ]
    grad = extra.dense_mlp[0].weight.grad[:, new_indices].abs().sum().item()
    if not grad > 0 or not torch.isfinite(loss):
        raise ValueError("New trajectory weights did not learn")
    opt.step()
    if torch.cuda.is_initialized():
        raise ValueError("CPU smoke initialized CUDA")
    record = {
        "device": "cpu",
        "iid_sequence_weights": True,
        "native_checkpoint": str(PARENT),
        "native_sha256": sha(PARENT),
        "real_feeds": len(ids),
        "real_candidates": int(n.sum()),
        "empty_histories": int((data.history_lengths == 0).sum()),
        "stored_inputs_before": native,
        "stored_inputs_after": view.view.n_inputs,
        "native_dense_before": cfg.n_dense,
        "native_dense_after": view.n_dense,
        "shuffled_nonfixed_rows": moved,
        "initial_max_logit_shift": errors,
        "nonzero_new_column_gradient": True,
        "checked_single_slate_vs_batched_export": True,
        "official_scores_requested_only_after_pretraining": True,
        "pilot_panel": receipt,
    }
    OUT.mkdir(exist_ok=True, parents=True)
    for p in (OUT / "smoke.json", Path(__file__).parent / "smoke.json"):
        p.write_text(json.dumps(record, indent=2) + "\n")
    print(record, flush=True)


if __name__ == "__main__":
    smoke()
