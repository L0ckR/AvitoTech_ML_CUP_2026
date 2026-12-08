"""Regression of masked candidate numeric ranks from past user-item vectors."""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.semantic_ids_20261118.quantize import load_vectors, unit

TRAIN = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
VAL = Path("/tmp/avito-model-plan/real_val")
KEYS = ("feed_id", "item_id")
NUMERIC = ("f1", "f2", "f3")
RAW_ITEM = ("item_id", "item_id__embedding_idx", "category_id")
SEED = 20261119
DAY = 86400


def feature_structure(paths):
    repeated = (
        pl.scan_parquet(paths)
        .select("feed_id", "category_id", *NUMERIC)
        .group_by("feed_id", "category_id")
        .agg(pl.len().alias("size"), *(pl.col(col).n_unique() for col in NUMERIC))
        .filter(pl.col("size") > 1)
    )
    measures = repeated.select(
        pl.len().alias("groups"),
        pl.col("size").sum().alias("rows"),
        *(
            pl.col("size").filter(pl.col(col) == 1).sum().alias(f"constant_{col}_rows")
            for col in NUMERIC
        ),
    ).collect().row(0, named=True)
    if measures["rows"] == 0 or measures["constant_f3_rows"] != measures["rows"]:
        raise ValueError("f3 must be constant within repeated feed/category groups")
    return measures


def groups(f, c):
    ix = np.flatnonzero((np.diff(f) != 0) | (np.diff(c) != 0)) + 1
    return np.r_[0, ix, len(f)]


def flat_rows(raw, labels):
    columns = (*RAW_ITEM, *NUMERIC) if labels else RAW_ITEM
    flat = (
        raw.with_row_index("feed_index").select("feed_index", "feed_id", *columns)
        .explode(*columns).sort("feed_id", "category_id", "item_id", "item_id__embedding_idx")
    )
    if labels:
        targets = [
            ((pl.col(column).fill_nan(None).rank().over("feed_id") - 0.5) /
             pl.col(column).count().over("feed_id").clip(1)).fill_null(0.5).alias(column)
            for column in NUMERIC
        ]
        flat = flat.with_columns(targets)
    return flat


def vector_inputs(raw, flat, vectors):
    ix = flat["item_id__embedding_idx"].to_numpy()
    observed = (ix >= 0) & (flat["item_id"].to_numpy() > 0)
    candidate = np.zeros((len(flat), vectors.shape[1]), dtype=np.float32)
    candidate[observed] = unit(vectors[ix[observed]])
    user = unit(raw["user_embedding"].list.to_array(vectors.shape[1]).to_numpy())
    return candidate, user, flat["feed_index"].to_numpy().astype(np.int64)


def eligible(flat):
    f, c = [flat[k].to_numpy() for k in ("feed_id", "category_id")]
    original = groups(f, c)
    n = np.diff(original)
    active = np.repeat(n >= 2, n)
    active &= (flat["item_id"].to_numpy() > 0) & (flat["item_id__embedding_idx"].to_numpy() >= 0)
    valid = flat.filter(pl.Series(active))
    f, c = (valid[k].to_numpy() for k in ("feed_id", "category_id"))
    repeat = groups(f, c)
    count = np.diff(repeat)
    return valid.filter(pl.Series(np.repeat(count >= 2, count)))


def torch_regression(outdir):
    import torch
    from torch import nn

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    paths = sorted((TRAIN / "impressions").glob("*.parquet"))
    if len(paths) != 16:
        raise ValueError("Unexpected local production raw shard count")
    source = pl.scan_parquet(paths).select(
        "feed_id", "timestamp", "user_id", "user_embedding", *RAW_ITEM, *NUMERIC,
    ).filter(pl.col("user_id") > 0)
    last = source.select(pl.col("timestamp").max()).collect().item()
    fit_cut = last - 3 * DAY
    hash_hold = (pl.col("user_id").hash(seed=SEED) % 5) == 0
    fit_raw = source.filter(
        (pl.col("timestamp") <= fit_cut) & (~hash_hold) & (pl.col("feed_id") % 8 == 0)
    ).sort("feed_id").collect()
    held_raw = source.filter(
        (pl.col("timestamp") > last - 2 * DAY) & hash_hold
    ).sort("feed_id").collect()
    if set(fit_raw["user_id"]) & set(held_raw["user_id"]):
        raise ValueError("Production fit and held users overlap")
    if fit_raw["timestamp"].max() >= held_raw["timestamp"].min():
        raise ValueError("Production fit and held periods overlap")
    vectors = load_vectors(TRAIN)
    fit = eligible(flat_rows(fit_raw, True))
    held = eligible(flat_rows(held_raw, True))
    print("P auxiliary rows", len(fit), len(held), flush=True)

    train_inputs = tuple(torch.from_numpy(a.copy()) for a in vector_inputs(fit_raw, fit, vectors))
    held_inputs = tuple(torch.from_numpy(a.copy()) for a in vector_inputs(held_raw, held, vectors))
    target = fit.select(NUMERIC).to_numpy(order="c").astype(np.float32)
    f, c = [fit[k].to_numpy() for k in ("feed_id", "category_id")]
    bounds = groups(f, c)
    rand = np.random.default_rng(SEED)
    perm = np.arange(len(fit))
    for a, b in zip(bounds[:-1], bounds[1:]):
        perm[a:b] = rand.permutation(perm[a:b])
    report = {
        "fit_rows": len(fit),
        "held_rows": len(held),
        "fit_feeds": fit["feed_id"].n_unique(),
        "held_feeds": held["feed_id"].n_unique(),
        "held_items_also_in_fit_fraction": float(np.isin(held["item_id"], fit["item_id"]).mean()),
        "held_earliest_timestamp": held_raw["timestamp"].min(),
        "fit_latest_timestamp": fit_raw["timestamp"].max(),
        "triplet_changed_fraction": float(np.any(target != target[perm], axis=1).mean()),
        "held": {},
    }

    def used(inputs, indexes):
        items, people, where = inputs
        x, u = items[indexes], people[where[indexes]]
        return torch.cat((x, u, x * u, (x - u).abs()), 1) * np.sqrt(x.shape[1])

    torch.manual_seed(SEED)
    init = nn.Sequential(
        nn.Linear(vectors.shape[1] * 4, 96), nn.LayerNorm(96), nn.GELU(),
        nn.Linear(96, 48), nn.GELU(), nn.Linear(48, len(NUMERIC)),
    )

    def predict(model, inputs):
        n = len(inputs[0])
        with torch.no_grad():
            return torch.cat([
                model(used(inputs, slice(a, min(a + 8192, n))))
                for a in range(0, n, 8192)
            ]).numpy()

    val_raw = pl.scan_parquet(VAL / "impressions/*.parquet").select(
        "feed_id", "timestamp", "user_embedding", *RAW_ITEM
    ).sort("feed_id").collect()
    if val_raw["timestamp"].min() <= last:
        raise ValueError("Production feature supervision overlaps randomized data")
    val = flat_rows(val_raw, False)
    val_inputs = tuple(torch.from_numpy(a.copy()) for a in vector_inputs(val_raw, val, load_vectors(VAL)))

    feats = val.select(KEYS)
    outcome = held.select(NUMERIC).to_numpy(order="c")
    hf, hc = [held[k].to_numpy() for k in ("feed_id", "category_id")]
    hbound = groups(hf, hc)

    def center(values):
        sizes = np.diff(hbound)
        center = np.add.reduceat(values, hbound[:-1], axis=0) / sizes[:, None]
        return values - np.repeat(center, sizes, axis=0)

    def evaluate(pred):
        yc, pc = center(outcome), center(pred)
        mse_centered = ((yc - pc)**2).mean(axis=0)
        variance = (yc**2).mean(axis=0)
        centered = [
            float(1 - m / v) if v > 1e-10 else None
            for m, v in zip(mse_centered, variance)
        ]
        mse = ((outcome - pred)**2).mean(axis=0)
        return {"within_group_r_squared": centered, "rmse": np.sqrt(mse).tolist()}

    report["held_within_group_target_std"] = np.sqrt(
        (center(outcome) ** 2).mean(axis=0)
    ).tolist()
    if report["held_within_group_target_std"][2] > 1e-5:
        raise ValueError("Unexpected variation in f3 ranks within held feed/category groups")

    for name, labels in (("actual", target), ("permuted", target[perm])):
        model = copy.deepcopy(init)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
        orders = torch.Generator().manual_seed(SEED)
        labels = torch.from_numpy(labels.copy())
        for epoch in range(2):
            for ix in torch.randperm(len(fit), generator=orders).split(2048):
                prediction = model(used(train_inputs, ix))
                loss = torch.nn.functional.mse_loss(prediction, labels[ix])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            print(name, "epoch", epoch + 1, "last batch MSE", loss.item(), flush=True)
        model.eval()
        report["held"][name] = evaluate(predict(model, held_inputs))
        predicted = predict(model, val_inputs)
        feats = feats.with_columns([
            pl.Series(f"{name}_{col}", predicted[:, k]) for k, col in enumerate(NUMERIC)
        ])
    ci, cu, fi = held_inputs
    ci, cu, fi = ci.numpy(), cu.numpy(), fi.numpy()
    similarity = np.sum(ci * cu[fi], axis=1)
    cosine = np.column_stack((np.ones(len(held)), similarity))
    # An optimistic reference fits its 6 coefficients directly in held P.
    cosine_coefficients = np.linalg.lstsq(cosine, outcome, rcond=None)[0]
    report["held"]["cosine_oracle_linear"] = evaluate(cosine @ cosine_coefficients)
    outdir.mkdir(parents=True, exist_ok=True)
    feats.sort(KEYS).write_parquet(outdir / "scores.parquet")
    (outdir / "auxiliary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report, flush=True)


def rank_readout(outdir):
    import lightgbm as lgb
    from experiments.target_039.new_signal.positive_regimes import (
        FIT_END, PREPARED, R02, TUNE_END, design, load_frame, ordinal, paired_bootstrap,
        per_feed_ndcg, score_frame,
    )
    from experiments.target_039.strong_supervision.measure import objective

    frame, neural = load_frame()
    cached = pl.read_parquet(outdir / "scores.parquet")
    if not frame.select(KEYS).equals(cached.select(KEYS)):
        raise ValueError("Auxiliary prediction candidate keys differ")
    base_names = [f"f{k}" for k in range(1, 6)]
    val_paths = sorted((PREPARED / "val").glob("*.parquet"))
    production_paths = sorted((PREPARED / "train").glob("*.parquet"))[:2]
    raw = pl.read_parquet(val_paths, columns=[*KEYS, *base_names]).sort(KEYS)
    if not frame.select(KEYS).equals(raw.select(KEYS)):
        raise ValueError("Numeric candidate keys differ")
    structure = {
        "production_first_two_parts": feature_structure(production_paths),
        "randomized": feature_structure(val_paths),
    }

    d = design(frame, neural)
    mask_feed = d["times"] <= FIT_END
    fit = mask_feed[d["row_group"]]
    widths = d["groups"][mask_feed]
    starts = np.r_[0, np.cumsum(widths)[:-1]]
    labels = d["candidate_labels"]
    positive = labels[fit] / np.repeat(np.add.reduceat(labels[fit], starts), widths)
    anchor = d["anchor"]
    x = np.column_stack((d["matrix"], raw.select(base_names).to_numpy())).astype(np.float32)
    settings = dict(
        objective=objective(anchor[fit], positive, starts, widths), num_leaves=15,
        min_data_in_leaf=256, learning_rate=0.035, lambda_l2=6.0, max_bin=63,
        num_threads=4, deterministic=True, force_col_wise=True, seed=SEED,
        metric="None", verbosity=-1,
    )
    reference = score_frame(
        R02 / "ensemble-validation.parquet", frame.filter(~fit)
    ).to_numpy()
    np.testing.assert_array_equal(reference, d["exact_r02"][~fit])
    f, ids = (v[~fit] for v in d["keys"])
    metrics = {"r02": per_feed_ndcg(f, labels[~fit], reference)[1]}
    for name in ("base", "actual", "permuted"):
        features = x
        if name != "base":
            extra = cached.select([f"{name}_{col}" for col in NUMERIC]).to_numpy()
            features = np.column_stack((x, extra)).astype(np.float32)
        ds = lgb.Dataset(features[fit], np.zeros(int(fit.sum()), dtype=np.float32))
        model = lgb.train(settings, ds, num_boost_round=64)
        score = anchor[~fit] + model.predict(features[~fit], num_threads=4)
        metrics[name] = per_feed_ndcg(f, labels[~fit], ordinal(f, ids, score))[1]
        print("R", name, flush=True)
    users, time = d["users"][~mask_feed], d["times"][~mask_feed]
    out = {}
    for wave, mask in (("early", time <= TUNE_END), ("late", time > TUNE_END)):
        out[wave] = {
            "feeds": int(mask.sum()),
            "ndcg": {name: float(v[mask].mean()) for name, v in metrics.items()},
            "delta": {
                f"actual_minus_{name}": paired_bootstrap(
                    (metrics["actual"] - metrics[name])[mask], users[mask]
                )
                for name in ("base", "permuted", "r02")
            },
        }
    if [int(mask_feed.sum()), *(v["feeds"] for v in out.values())] != [7543, 2069, 4811]:
        raise ValueError("Unexpected randomized split sizes")
    report = {
        "production": json.loads((outdir / "auxiliary.json").read_text()),
        "randomized": out,
        "feature_structure": structure,
    }
    (outdir / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "assess"))
    parser.add_argument("output", type=Path, help="Directory for predictions and report JSONs")
    conf = parser.parse_args()
    if conf.stage == "train":
        torch_regression(conf.output)
    else:
        rank_readout(conf.output)
