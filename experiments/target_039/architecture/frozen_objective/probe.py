"""Compare ranking objectives while fitting only the last linear layer."""

import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data import CHECKPOINT, cache_path, load_val
from pilot import evaluate, reference

from compare import paired_bootstrap
from neural_data import collate_feeds
from neural_model import HistoryRanker, ndcg_loss, ranking_loss
from neural_train import FIT_END, TUNE_END


@torch.no_grad()
def cache_activations(data, model, batch_size):
    layer = model.head[-1]
    rows = torch.empty((len(data.keys), layer.in_features), dtype=torch.float32)
    logits = np.empty(len(data.keys), dtype=np.float32)
    current = []

    def grab(_layer, values):
        current.append(values[0])

    hook = layer.register_forward_pre_hook(grab)
    history = np.diff(data.history_offsets)
    order = np.lexsort((np.diff(data.offsets), history // 16))
    started = time.monotonic()
    try:
        for start in range(0, len(order), batch_size):
            subset = order[start : start + batch_size]
            batch = collate_feeds([data[i] for i in subset])
            valid = ~batch["candidate_padding"]
            raw = model(batch)[valid]
            indices = np.concatenate(
                [np.arange(data.offsets[i], data.offsets[i + 1]) for i in subset]
            )
            saved = current.pop()[valid]
            if not torch.isfinite(saved).all():
                raise FloatingPointError("Nonfinite cached activations")
            rows[indices] = saved
            logits[indices] = raw.numpy()
            if start % (batch_size * 128) == 0:
                print(
                    json.dumps(
                        {
                            "cached_feeds": min(start + batch_size, len(order)),
                            "elapsed": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
    finally:
        hook.remove()
    return rows, logits


def minibatches(inputs, labels, offsets, fit, batch_size, rng):
    order = fit[np.argsort(np.diff(offsets)[fit], kind="stable")]
    # Preserve narrow slate length ranges and use the same seeded batches across both arms.
    width = 4 * batch_size
    chunks = [order[i : i + width] for i in range(0, len(order), width)]
    rng.shuffle(chunks)
    for chunk in chunks:
        permutation = rng.permutation(chunk)
        for start in range(0, len(permutation), batch_size):
            ids = permutation[start : start + batch_size]
            slices = [slice(offsets[i], offsets[i + 1]) for i in ids]
            x = pad_sequence([inputs[row] for row in slices], batch_first=True)
            y = pad_sequence([labels[row] for row in slices], batch_first=True)
            counts = torch.from_numpy(np.diff(offsets)[ids])
            padding = torch.arange(y.shape[1]) >= counts[:, None]
            yield x, y, padding


def fit_head(layer_state, inputs, labels, offsets, splits, references, args, objective):
    linear = nn.Linear(inputs.shape[1], 1)
    linear.load_state_dict(layer_state)
    optimizer = torch.optim.AdamW(
        linear.parameters(), lr=args.learning_rate, weight_decay=0.01
    )
    rng = np.random.default_rng(args.seed)
    fit, tune, late = splits

    @torch.inference_mode()
    def score(indices, prior):
        selected = slice(offsets[indices[0]], offsets[indices[-1] + 1])
        return evaluate(linear(inputs[selected]).squeeze(-1).numpy(), prior)

    best, curve = None, []
    for epoch in range(args.epochs + 1):
        losses = []
        if epoch:
            for x, y, pad in minibatches(inputs, labels, offsets, fit, args.batch, rng):
                logits = linear(x).squeeze(-1)
                loss = ranking_loss(logits, y, pad, kind=objective)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(linear.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
        metric = score(tune, references[0])
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else None,
            "tune": {name: float(v.mean()) for name, v in metric.items()},
        }
        curve.append(row)
        print(json.dumps({"objective": objective, **row}), flush=True)
        if best is None or row["tune"]["blend25"] > best[0]:
            best = (
                row["tune"]["blend25"],
                epoch,
                {k: v.clone() for k, v in linear.state_dict().items()},
            )
    linear.load_state_dict(best[2])
    result = {
        name: score(indices, prior)
        for name, indices, prior in zip(("tune", "late"), (tune, late), references)
    }
    return {"selected_epoch": best[1], "curve": curve}, result


def run(args):
    import polars as pl

    started = time.monotonic()
    torch.set_num_threads(args.threads)
    data, state = load_val()
    model = HistoryRanker(**state["model_params"])
    model.load_state_dict(state["state_dict"])
    model.eval()
    weights = {
        name: value.clone() for name, value in model.head[-1].state_dict().items()
    }
    inputs, original = cache_activations(data, model, 16)
    with torch.inference_mode():
        np.testing.assert_allclose(
            model.head[-1](inputs).squeeze(-1).numpy(), original, rtol=1e-5, atol=2e-5
        )
    cache = cache_path(args.cache)
    cached = data.keys.join(
        pl.read_parquet(cache),
        on=["feed_id", "item_id"],
        validate="1:1",
        maintain_order="left",
    )
    np.testing.assert_array_equal(cached["target"].to_numpy(), data.targets.numpy())
    if (
        len(cached) != len(original)
        or not np.isfinite(cached["score"].to_numpy()).all()
    ):
        raise ValueError("Published earlier CPU teacher cache has incomplete rows")
    max_error = float(np.abs(original - cached["score"].to_numpy()).max())
    if max_error > 2e-5:
        raise ValueError(f"Production teacher scoring changed by {max_error}")
    offsets = data.offsets.copy()
    y = data.targets.clone()
    ts = data.feeds["timestamp"].to_numpy()
    splits = tuple(
        np.flatnonzero(mask)
        for mask in (
            ts <= FIT_END,
            (ts > FIT_END) & (ts <= TUNE_END),
            ts > TUNE_END,
        )
    )
    if tuple(len(indices) for indices in splits) != (7543, 2069, 4811):
        raise ValueError("Unexpected chronology and feed counts")
    refs = tuple(reference(data, ix) for ix in splits[1:])
    del data, model, state, original, cached, ts
    results, by_objective = {}, {}
    for objective in ("listnet", "ndcg"):
        results[objective], by_objective[objective] = fit_head(
            weights,
            inputs,
            y,
            offsets,
            splits,
            refs,
            args,
            objective,
        )
    stats = {}
    for key, ref in zip(("tune", "late"), refs):
        control, treatment = (by_objective[name][key] for name in ("listnet", "ndcg"))
        users = ref[3]
        stats[key] = {
            "ndcg": {
                name: float(v.mean())
                for name, v in (
                    ("r02", treatment["r02"]),
                    ("listnet_single", control["single"]),
                    ("ndcg_single", treatment["single"]),
                    ("listnet_blend", control["blend25"]),
                    ("ndcg_blend", treatment["blend25"]),
                )
            },
            "ndcg_single_vs_listnet_single": paired_bootstrap(
                treatment["single"] - control["single"], users
            ),
            "ndcg_blend_vs_listnet_blend": paired_bootstrap(
                treatment["blend25"] - control["blend25"], users
            ),
            "ndcg_blend_vs_r02": paired_bootstrap(
                treatment["blend25"] - treatment["r02"], users
            ),
        }
    contents = inspect.getsource(ranking_loss) + inspect.getsource(ndcg_loss)
    return {
        "configuration": {
            "seed": args.seed,
            "batch": args.batch,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "loss_function_sha256": hashlib.sha256(contents.encode()).hexdigest(),
            "model_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        },
        "cached_candidate_rows": len(inputs),
        "cached_activation_width": inputs.shape[1],
        "production_teacher_max_logit_delta": max_error,
        "curves": results,
        "metrics": stats,
        "elapsed_seconds": time.monotonic() - started,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument(
        "--cache", type=Path, default=Path("/tmp/avito-goal-039-architecture")
    )
    p.add_argument("--output", type=Path, default=HERE / "results.json")
    args = p.parse_args()
    results = run(args)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
