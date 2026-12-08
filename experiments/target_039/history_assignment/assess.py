"""Test transfer of historical assignment logits on chronological randomized feeds."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.new_signal.positive_regimes import FIT_END, KEYS, R02, TUNE_END, design, load_frame, score_frame
from experiments.target_039.strong_supervision.measure import objective

SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
SEED = 666
ROUNDS = 64


def run(args):
    metadata = json.loads((args.source / "assignment.json").read_text())
    feature_path = args.source / "features.parquet"
    scores = pl.read_parquet(feature_path).sort(KEYS)
    frame, archive = load_frame()
    if len(frame) != metadata["randomized_candidates"] or not frame.select(KEYS).equals(scores.select(KEYS)):
        raise ValueError("Archived and new keys must match across all 14,423 randomized feeds")
    d = design(frame, archive)
    fit_feeds = d["times"] <= FIT_END
    fit = fit_feeds[d["row_group"]]
    if int(fit_feeds.sum()) != 7543:
        raise ValueError("Expected original user-OOF training window")
    rows = ~fit
    held = frame.filter(rows)
    reference = score_frame(R02 / "ensemble-validation.parquet", held).to_numpy()
    np.testing.assert_array_equal(d["exact_r02"][rows], reference)
    feed, item = (x[rows] for x in d["keys"])
    target = d["candidate_labels"][rows]
    sizes = d["groups"][fit_feeds]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    raw = d["candidate_labels"][fit]
    targets = raw / np.repeat(np.add.reduceat(raw, starts), sizes)
    anchor = d["anchor"]
    common = np.column_stack((d["matrix"], scores["history_available"].to_numpy(), scores["cosine"].to_numpy()))
    params = {
        "objective": objective(anchor[fit], targets, starts, sizes), "num_leaves": 15,
        "min_data_in_leaf": 256, "learning_rate": 0.035, "lambda_l2": 6.0, "max_bin": 63,
        "metric": "None", "verbosity": -1, "deterministic": True, "force_col_wise": True,
        "num_threads": args.threads, "seed": SEED,
    }
    metrics = {"r02": per_feed_ndcg(feed, target, reference)[1]}
    latent_size = sum(name.startswith("real_latent_") for name in scores.columns) if args.latent else 0
    if args.latent and (latent_size != 16 or sum(name.startswith("shuffled_latent_") for name in scores.columns) != latent_size):
        raise ValueError("Both matched teachers must provide 16 latent components")
    for arm in ("cosine", "shuffled", "real"):
        addition = scores[arm].to_numpy()
        if latent_size and arm != "cosine":
            predictor = scores.select([f"{arm}_latent_{i}" for i in range(latent_size)]).to_numpy()
        else:
            predictor = np.zeros((len(scores), latent_size), dtype=np.float32)
        values = np.column_stack((common, addition, predictor)).astype(np.float32)
        data = lgb.Dataset(values[fit], label=np.zeros(fit.sum(), dtype=np.float32))
        model = lgb.train(params, data, num_boost_round=ROUNDS)
        logit = anchor[rows] + model.predict(values[rows], num_threads=args.threads)
        rank = ordinal(feed, item, logit)
        metrics[arm] = per_feed_ndcg(feed, target, rank)[1]
        metrics[f"blend_{arm}"] = per_feed_ndcg(feed, target, ordinal(feed, item, 3 * reference + rank))[1]
        print(f"Fitted {arm} on {int(fit_feeds.sum()):,} feeds", flush=True)

    ids, eval_sizes = np.unique(feed, return_counts=True)
    sid = pl.read_parquet(SID).join(pl.DataFrame({"feed_id": ids}), on="feed_id", how="semi").sort("feed_id")
    if not np.array_equal(sid["feed_id"].to_numpy(), ids):
        raise ValueError("SID policy lacks the complete held-out set")
    np.testing.assert_allclose(metrics["r02"], sid["r02"].to_numpy(), atol=1e-12, rtol=0)
    sid_active = (eval_sizes >= 51) & (eval_sizes <= 119)
    inc = np.where(sid_active, sid["deployment_behavioral"].to_numpy(), metrics["r02"])
    metrics["sid"] = inc
    metrics["preserve_sid_real"] = np.where(sid_active, inc, metrics["blend_real"])
    users = d["users"][~fit_feeds]
    cluster = np.where(users > 0, users, -1 - ids.astype(np.int64))
    early = d["times"][~fit_feeds] <= TUNE_END
    contrasts = (("real", "cosine"), ("real", "shuffled"), ("real", "r02"),
                 ("blend_real", "blend_cosine"), ("blend_real", "r02"), ("preserve_sid_real", "sid"))
    return {
        "assignment_report_sha256": digest(args.source / "assignment.json"),
        "feature_sha256": digest(feature_path),
        "fit_feeds": int(fit_feeds.sum()), "rounds": ROUNDS,
        "ranking_features_per_arm": common.shape[1] + 1 + latent_size, "latent_components_per_teacher": latent_size,
        "splits": {
            name: {"feeds": int(mask.sum()), "ndcg": {k: float(v[mask].mean()) for k, v in metrics.items()},
                   "comparisons": {f"{a}_vs_{b}": paired_bootstrap((metrics[a] - metrics[b])[mask], cluster[mask])
                                   for a, b in contrasts}}
            for name, mask in (("early", early), ("late", ~early))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--latent", action="store_true", help="Add the fixed production PCA components")
    opts = parser.parse_args()
    opts.output.write_text(json.dumps(run(opts), indent=2, allow_nan=False) + "\n")
