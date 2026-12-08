"""Score original P0 checkpoints and compare them to the coverage v1 continuations."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.checkpoint_bridge.measure import FEATURES, PREPARATION, RAW, model_of, sorted_scores
from experiments.target_039.production_coverage.full_compare import load_prediction, load_reference
from neural_data import FeedData
from neural_train import FIT_END, predictions

ROOT = Path(__file__).resolve().parents[3]
SEEDS = (42, 666)
CHECKPOINTS = ROOT / "solution/history-neural-fulltrain-r02"
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
REMOTE = Path("/tmp/avito-production-coverage-kaggle-results-v1")
PRIOR = Path("/tmp/avito-coverage-delta-data/priors/item_priors.parquet")
ARMS = ("p0", "wide", "repeat", "repeat_norm", "r0", "r0_wide_half", "r0_repeat_half")


def save_report(path, report):
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def inference_data(prior, archive):
    data = FeedData(RAW, features=FEATURES, prior_table=prior, feature_names=archive["feature_names"],
                    history_limit=archive["model_params"]["history_limit"])
    data.set_normalization(archive["normalization"])
    held = np.flatnonzero(data.feeds["timestamp"].to_numpy() > FIT_END)
    sizes, history = np.diff(data.offsets), np.diff(data.history_offsets)
    return data, held[np.lexsort((sizes[held], history[held] // 16))]


def p0_scores(args, baseline, prior_sha):
    cached_path = args.work_dir / "p0-report.json"
    cached = json.loads(cached_path.read_text()) if cached_path.is_file() else {}
    data, held = None, None
    scores, receipts = {}, {}
    for seed in SEEDS:
        source = CHECKPOINTS / f"seed-{seed}/pretrained.pt"
        output = args.work_dir / f"p0-{seed}.parquet"
        receipt = cached.get("seeds", {}).get(str(seed), {})
        source_sha = digest(source)
        if output.is_file():
            if (cached.get("prior_sha256"), receipt.get("sha256"), receipt.get("prediction_sha256")) != (
                prior_sha, source_sha, digest(output)
            ):
                raise ValueError(f"Prediction cache for seed {seed} differs from its receipt")
        else:
            archive = torch.load(source, map_location="cpu", weights_only=True)
            if archive["epoch"] != 0:
                raise ValueError("Expected the original production checkpoint")
            if data is None:
                data, held = inference_data(args.prior, archive)
            elif data.feature_names != archive["feature_names"]:
                raise ValueError("The production checkpoint expects different features")
            else:
                data.set_normalization(archive["normalization"])
            raw = predictions(model_of(archive), data, held, SimpleNamespace(batch_size=24, device="cpu"))
            values = sorted_scores(raw, baseline)
            temporary = output.with_suffix(".parquet.partial")
            baseline.select("feed_id", "item_id", "target", "tuning").with_columns(
                pl.Series("score", values)
            ).write_parquet(temporary, compression="zstd")
            temporary.replace(output)
        scores[seed] = load_prediction(output, baseline)["score"].to_numpy().astype(np.float64)
        receipts[str(seed)] = {"seed": seed, "sha256": source_sha, "prediction_sha256": digest(output)}
        cached["prior_sha256"] = prior_sha
        cached.setdefault("seeds", {})[str(seed)] = {**receipt, **receipts[str(seed)]}
        save_report(cached_path, cached)
    return scores, receipts


def evaluate(args):
    prior_sha = digest(args.prior)
    preparation = json.loads(PREPARATION.read_text())
    prior_record = [entry for entry in preparation["prior_map"]["tables"] if entry["path"] == "priors/item_priors.parquet"]
    if len(prior_record) != 1 or prior_sha != prior_record[0]["sha256"]:
        raise ValueError("The prior table must match the original Kaggle run")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    baseline, meta, base_ranks, _, incumbent, _ = load_reference(RAW, CHECKPOINTS, SID)
    original, receipts = p0_scores(args, baseline, prior_sha)
    feed, item, target = (baseline[k].to_numpy() for k in ("feed_id", "item_id", "target"))
    users, early = meta["user_cluster"].to_numpy(), meta["tuning"].to_numpy()
    waves = {"early": early, "late": ~early, "all": np.ones_like(early)}
    counts = meta["n_candidates"].to_numpy().astype(np.int64)
    starts = np.r_[0, counts.cumsum()[:-1]]
    groups = np.repeat(np.arange(len(meta)), counts)
    gate = meta["sid_active"].to_numpy()
    early_rows = early[groups]
    weights = 1.0 / counts[groups[early_rows]]

    def rms(delta):
        centered = delta - np.add.reduceat(delta, starts)[groups] / counts[groups]
        return float(np.sqrt(np.dot(weights, centered[early_rows] ** 2) / early.sum()))

    def ndcg(ranks):
        return per_feed_ndcg(feed, target, ranks)[1]

    def paired(left, right, wave):
        return paired_bootstrap((left - right)[wave], users[wave])

    arm_rank = {}
    seed_pairs = {
        "wide_vs_p0": ("wide", "p0"),
        "repeat_vs_p0": ("repeat", "p0"),
        "wide_vs_norm_matched_repeat": ("wide", "repeat_norm"),
        "r0_with_half_wide_offset_vs_r0": ("r0_wide_half", "r0"),
        "r0_with_half_repeat_offset_vs_r0": ("r0_repeat_half", "r0"),
    }
    for seed in SEEDS:
        folder = args.remote / f"seed-{seed}"
        files = (folder / "wide/validation-P.parquet", folder / "repeat/validation-P.parquet",
                 folder / "r_only/validation-R.parquet")
        wide, repeat, r0 = (load_prediction(path, baseline)["score"].to_numpy().astype(np.float64)
                            for path in files)
        p0 = original[seed]
        wide_delta, repeat_delta = wide - p0, repeat - p0
        wide_rms, repeat_rms = rms(wide_delta), rms(repeat_delta)
        if repeat_rms <= 0:
            raise ValueError("Cannot rescale a constant repeat offset")
        shrink = wide_rms / repeat_rms
        candidate = (p0, wide, repeat, p0 + shrink * repeat_delta, r0,
                     r0 + 0.5 * wide_delta, r0 + 0.5 * repeat_delta)
        ranks = {key: ordinal(feed, item, val) for key, val in zip(ARMS, candidate, strict=True)}
        arm_rank[seed] = ranks
        metrics = {key: ndcg(val) for key, val in ranks.items()}
        receipts[str(seed)].update(
            p0_ndcg={wave: float(metrics["p0"][take].mean()) for wave, take in waves.items()},
            early_logit_delta_rms={"wide": wide_rms, "repeat": repeat_rms},
            repeat_shrink=shrink,
            remote_prediction_sha256={str(path.relative_to(folder)): digest(path) for path in files},
            comparisons={wave: {name: paired(metrics[a], metrics[b], take) for name, (a, b) in seed_pairs.items()}
                         for wave, take in waves.items()},
        )

    result = {"sid": incumbent}
    for key in ARMS:
        rank = ordinal(feed, item, 0.5 * (arm_rank[42][key] + arm_rank[666][key]))
        result[key] = ndcg(rank)
        result[f"preserve_sid_{key}"] = np.where(gate, incumbent, ndcg(ordinal(feed, item, 3 * base_ranks + rank)))
    pairs = list(seed_pairs.values())
    pairs.extend((f"preserve_sid_{a}", f"preserve_sid_{b}") for a, b in tuple(pairs))
    pairs.extend((f"preserve_sid_{arm}", "sid") for arm in ARMS)
    return {"prior_sha256": prior_sha, "feeds": meta.height, "candidates": baseline.height, "seeds": receipts,
            "two_seed_ensemble": {
                wave: {"ndcg": {key: float(val[take].mean()) for key, val in result.items()},
                       "comparisons": {f"{a}_vs_{b}": paired(result[a], result[b], take) for a, b in pairs}}
                for wave, take in waves.items()
            }}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work-dir", type=Path, required=True)
    cli.add_argument("--prior", type=Path, default=PRIOR)
    cli.add_argument("--remote", type=Path, default=REMOTE)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    save_report(args.output, evaluate(args))
