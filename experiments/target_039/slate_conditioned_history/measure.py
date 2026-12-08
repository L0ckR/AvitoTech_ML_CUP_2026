"""Compare first-block slate-conditioned history with the original r02 mask."""

import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.phoenix_isolation.scale.measure import ORIGINAL, SEEDS, WEIGHT, create_model, make_plan
from experiments.target_039.terminal_mask import measure as reference
from neural_data import collate_feeds
from neural_train import FIT_END, TUNE_END


ARMS = ("standard", "slate")
HERE = Path(__file__).resolve().parent


@contextmanager
def slate_attention(model):
    def open_first_block(_module, args, kwargs):
        mask = kwargs["src_mask"]
        kwargs["src_mask"] = torch.zeros_like(mask)
        return args, kwargs

    with model.encoder.layers[0].register_forward_pre_hook(open_first_block, with_kwargs=True):
        yield


def audit_attention(model, data, fit_indices):
    sizes = np.diff(data.offsets)
    histories = np.diff(data.history_offsets)
    fixture = fit_indices[(sizes[fit_indices] > 4) & (histories[fit_indices] > 0)][:16]
    original = collate_feeds([data[int(index)] for index in fixture])
    padding = original["candidate_padding"]
    prefix = original["history_padding"].shape[1] + 1
    candidate_keys = [key for key in original if key.startswith("candidate_")]
    order = torch.arange(padding.shape[1] - 1, -1, -1)
    permuted = {key: value[:, order] if key in candidate_keys else value for key, value in original.items()}
    padded = {**original, "candidate_embeddings": original["candidate_embeddings"] + 1000 * padding[..., None]}
    valid_embeddings = ~padding & original["candidate_embeddings"].ne(0).any(dim=-1)
    valid_history = ~original["history_padding"]
    probe = torch.linspace(-1, 1, model.item.out_features)
    model.eval()
    diagnostics = {}
    for arm in ARMS:
        blocks, masks = [], []

        def save_first_output(_module, _args, output):
            blocks.append(output)

        def save_mask(_module, _args, kwargs):
            masks.append(kwargs["src_mask"])

        embedding = original["candidate_embeddings"].float().requires_grad_()
        with slate_attention(model) if arm == "slate" else nullcontext():
            first, second = model.encoder.layers
            with (
                first.register_forward_hook(save_first_output),
                first.register_forward_pre_hook(save_mask, with_kwargs=True),
                second.register_forward_pre_hook(save_mask, with_kwargs=True),
            ):
                logits = model({**original, "candidate_embeddings": embedding})
            grad, = torch.autograd.grad((blocks[0][:, 1:prefix][valid_history] * probe).sum(), embedding)
            with torch.inference_mode():
                permuted_logits = model(permuted)[:, order]
                padded_logits = model(padded)
        expected = torch.zeros_like(masks[0])
        expected[:prefix, prefix:] = True if expected.dtype == torch.bool else -torch.inf
        torch.testing.assert_close(masks[1], expected, rtol=0, atol=0)
        torch.testing.assert_close(masks[0], expected if arm == "standard" else torch.zeros_like(expected),
                                   rtol=0, atol=0)
        torch.testing.assert_close(logits, permuted_logits, rtol=0, atol=1e-5)
        torch.testing.assert_close(logits, padded_logits, rtol=0, atol=1e-5)
        diagnostics[arm] = {
            "max_history_derivative_to_real_candidate": float(grad[valid_embeddings].abs().max()),
            "max_history_derivative_to_padded_candidate": float(grad[padding].abs().max()),
            "max_candidate_permutation_logit_delta": float((logits - permuted_logits).detach().abs().max()),
            "max_padding_perturbation_logit_delta": float((logits - padded_logits).detach().abs().max()),
        }
    if (
        diagnostics["standard"]["max_history_derivative_to_real_candidate"] != 0
        or diagnostics["slate"]["max_history_derivative_to_real_candidate"] <= 0
        or any(arm["max_history_derivative_to_padded_candidate"] != 0 for arm in diagnostics.values())
    ):
        raise ValueError(diagnostics)
    return {"feeds": len(fixture), "valid_history_events": int(valid_history.sum()), "arms": diagnostics}


def contrasts(suffixes):
    pairs = []
    for suffix in suffixes:
        standard, slate = f"standard{suffix}", f"slate{suffix}"
        blend_standard, blend_slate = f"preserve_sid_{standard}", f"preserve_sid_{slate}"
        pairs.extend(((slate, standard), (slate, "r02"), (blend_slate, blend_standard), (blend_slate, "sid")))
    return pairs


def averaged_ranks(first, second):
    keys = ["feed_id", "item_id", "target"]
    if not first.select(keys).equals(second.select(keys)):
        raise ValueError("Seed candidate keys or labels differ")
    f, i = (first[column].to_numpy() for column in keys[:2])
    ranks = ordinal(f, i, first["score"].to_numpy()) + ordinal(f, i, second["score"].to_numpy())
    return first.with_columns(pl.Series("score", ranks))


def write_report(path, report):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    details, predictions = {}, {}
    archived = json.loads((HERE.parent / "phoenix_isolation/scale/results.json").read_text())
    for seed in SEEDS:
        anchor = ORIGINAL / f"seed-{seed}/pretrained.pt"
        chk = torch.load(anchor, map_location="cpu", weights_only=True)
        source = json.loads(anchor.with_name("run.json").read_text())["pretraining"]
        anchor_sha = digest(anchor)
        if (chk["epoch"], chk["model_params"]["history_limit"], source["feeds"], len(source["parts"])) != (0, 256, 3151208, 512):
            raise ValueError("Unexpected original production checkpoint or pretraining provenance")
        if anchor_sha != archived["seeds"][str(seed)]["anchor_sha256"]:
            raise ValueError("A different initialization was used for the previous standard-arm control")
        data = reference.load_data(reference.VAL, reference.FEATURES, chk)
        timestamps, users, feed_ids = (data.feeds[key].to_numpy() for key in ("timestamp", "user_id", "feed_id"))
        early = np.flatnonzero(timestamps <= FIT_END)
        held = np.flatnonzero(timestamps > FIT_END)
        fit = early[(users[early] <= 0) | ~np.isin(users[early], users[held])]
        if (len(fit), len(early), int((timestamps[held] <= TUNE_END).sum()), int((timestamps[held] > TUNE_END).sum())) != (7533, 7543, 2069, 4811):
            raise ValueError("Unexpected fit exclusions or official randomized time split")
        fit_plan = make_plan(data, fit, seed)
        reference.SEED = seed
        details[seed] = {
            "anchor_sha256": anchor_sha,
            "production_feeds": source["feeds"],
            "production_shards": len(source["parts"]),
            "fit_feeds": len(fit),
            "held_candidate_rows": int(np.diff(data.offsets)[held].sum()),
            "fit_feed_order_sha256": sha256(feed_ids[np.concatenate(fit_plan)].astype("<i8").tobytes()).hexdigest(),
            "audit": audit_attention(create_model(chk, seed), data, fit),
            "training": {},
        }
        print(json.dumps({"seed": seed, **details[seed]}), flush=True)
        for arm in ARMS:
            model = create_model(chk, seed)
            arm_start = time.monotonic()
            with slate_attention(model) if arm == "slate" else nullcontext():
                stats = reference.fit(model, data, fit_plan, None, None, stage=1)
                stats["train_seconds"] = time.monotonic() - arm_start
                stats["encoder_delta_l2"] = float(torch.linalg.vector_norm(model.state_dict()[WEIGHT] - chk["state_dict"][WEIGHT]))
                if (stats["actual_steps"], stats["positive_feeds_in_loss"]) != (236, 7533) or stats["encoder_delta_l2"] <= 0:
                    raise ValueError(stats)
                print(json.dumps({"seed": seed, "arm": arm, **stats}), flush=True)
                label = f"{arm}_{seed}"
                predictions[label] = reference.score(model, data, held, 32)
            stats["train_and_score_seconds"] = time.monotonic() - arm_start
            prediction_path = args.output / f"{label}.parquet"
            predictions[label].write_parquet(prediction_path)
            stats["predictions_sha256"] = digest(prediction_path)
            details[seed]["training"][arm] = stats
        individual = {key: value for key, value in predictions.items() if key.endswith(f"_{seed}")}
        split_scores = reference.evaluate(data, individual, contrasts((f"_{seed}",)))
        for split, group in split_scores.items():
            standard = f"standard_{seed}"
            np.testing.assert_allclose(group["ndcg"][standard], archived["splits"][split]["ndcg"][standard],
                                       atol=1e-10, rtol=0)
        write_report(args.output / f"seed-{seed}.json", {"run": details[seed], "splits": split_scores})
        print(json.dumps({"seed": seed, "ndcg": {split: values["ndcg"] for split, values in split_scores.items()}}), flush=True)
    for arm in ARMS:
        predictions[arm] = averaged_ranks(*(predictions[f"{arm}_{seed}"] for seed in SEEDS))
    splits = reference.evaluate(data, predictions, contrasts((*(f"_{seed}" for seed in SEEDS), "")))
    write_report(args.output / "results.json", {
        "threads": args.threads,
        "torch_version": torch.__version__,
        "runner_sha256": digest(Path(__file__)),
        "seeds": details,
        "splits": splits,
        "elapsed_seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
