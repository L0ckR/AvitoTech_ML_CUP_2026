"""Cold-item production response density across neighboring catalog vectors."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.target_039.conditional_item_utility.measure import (
    CUT, NUM_CELLS, apply_effect, normalize_by_feed, starts,
)
from experiments.target_039.retrieval.measure import (
    FIT_END, OOF, R02, SEEDS, TRAIN, TUNE_END, VAL, fit_logit, load_scores, load_vectors,
    ordinal, paired_statistics, per_feed_ndcg,
)

COUNTS = Path("/tmp/avito-fulltrain/target-039-results/full-item-039-bundle/item-aggregates.parquet")
KEYS = ["feed_id", "item_id"]
INDEX = "item_id__embedding_idx"
POSCOLS = ["item_id", INDEX, "pos", "category_id", "target", "f1", "f4", "f5"]
SEED = 90528
BOOK_SIZE = 96


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify_sources(train_paths, val_paths):
    declared = json.loads((TRAIN / "staging-complete.json").read_text())
    official = {record["path"]: record for record in declared["files"]}
    embedding_files = [TRAIN / "item_embeddings" / name for name in ("data.meta", "data.memmap")]
    production = {}
    for path in [*train_paths, *embedding_files]:
        record = official[path.relative_to(TRAIN).as_posix()]
        actual = digest(path)
        if actual != record["sha256"]:
            raise ValueError(f"Production input differs from checked archive extraction: {path}")
        production[record["member"]] = {"sha256": actual, "crc32": record["crc32"]}
    val_inputs = [*val_paths, VAL / "data.meta", VAL / "data.memmap"]
    return {
        "production": production,
        "val": {path.relative_to(VAL).as_posix(): digest(path) for path in val_inputs},
        "r02_sha256": digest(R02 / "ensemble-validation.parquet"),
        "r02_fit_oof": {str(seed): digest(OOF / f"oof_nn_seed-{seed}.parquet") for seed in SEEDS},
        "full_item_aggregate_sha256": digest(COUNTS),
    }


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)


def explode(frame):
    sizes = frame["item_id"].list.len().to_numpy().astype(np.int32)
    x = frame.with_columns(pl.col("pos").list.max().alias("max_pos")).explode(POSCOLS)
    pos, maxpos, category, *f = (x[k].to_numpy() for k in ("pos", "max_pos", "category_id", "f1", "f4", "f5"))
    position_bin = np.digitize(pos, [1, 5, 15, 30, 80, 150])
    terminal = np.where(maxpos < 30, maxpos - 2, maxpos) == pos
    a, b, c = (np.digitize(np.nan_to_num(v, nan=.5), [.33, .66]) for v in f)
    cell = ((category.astype(np.int32) * 7 + position_bin) * 2 + terminal) * 27 + 9 * a + 3 * b + c
    return x, cell, sizes


def collect(files):
    order = np.random.default_rng(SEED).permutation(len(files))
    calibration = set(order[:4].tolist())
    counts, responses = np.zeros(NUM_CELLS), np.zeros(NUM_CELLS)
    cols = ["feed_id", "timestamp", *POSCOLS]
    frames = [[], []]
    for i, path in enumerate(files):
        p = pl.scan_parquet(path).select(cols)
        common = ["feed_id", "item_id", INDEX, "category_id", "target", "timestamp"]
        for fit, expr in enumerate([pl.col("timestamp") < CUT, pl.col("timestamp") >= CUT]):
            cap = 1536 if fit == 0 else 640
            run = p.filter(expr).sort(pl.col("feed_id").hash(seed=SEED), "feed_id").head(cap).collect()
            x, cell, sizes = explode(run)
            if fit == 0 and i in calibration:
                counts += np.bincount(cell, minlength=NUM_CELLS)
                mass = normalize_by_feed(x["target"].to_numpy().astype(np.float32), sizes)
                responses += np.bincount(cell, weights=mass, minlength=NUM_CELLS)
            else:
                frames[fit].append((x.select(common), cell, sizes))
    offset = (responses + .2) / (counts + 20)
    data = []
    for packets in frames:
        x = pl.concat([p[0] for p in packets])
        cell = np.concatenate([p[1] for p in packets])
        sizes = np.concatenate([p[2] for p in packets])
        p0 = normalize_by_feed(offset[cell].astype(np.float32), sizes)
        data.append((x, cell, sizes, p0))
    return data


def vector_clusters(train, vectors):
    rng = np.random.default_rng(SEED)
    index = train[INDEX].to_numpy()
    item = train["item_id"].to_numpy()
    cat = train["category_id"].to_numpy()
    centers = {}
    for c in np.unique(cat):
        rows = np.flatnonzero((cat == c) & (index >= 0) & (item > 0))
        _, unique = np.unique(item[rows], return_index=True)
        rows = rows[unique]
        if not rows.size:
            continue
        rows = np.sort(rng.choice(rows, min(4096, len(rows)), replace=False))
        x = unit(vectors[index[rows]].astype(np.float32))
        x = x[x.any(1)]
        n = min(BOOK_SIZE, max(4, len(x) // 24), len(x))
        if n < 4:
            continue
        prototypes = x[rng.choice(len(x), n, replace=False)]
        for _ in range(6):
            bucket = (x @ prototypes.T).argmax(1)
            counts = np.bincount(bucket, minlength=n)
            updated = np.empty_like(prototypes)
            for coord in range(x.shape[1]):
                updated[:, coord] = np.bincount(bucket, weights=x[:, coord], minlength=n)
            keep = counts > 0
            prototypes[keep] = unit(updated[keep])
        centers[int(c)] = prototypes
    return centers


def encode(x, vectors, centers):
    ix = x[INDEX].to_numpy()
    cat = x["category_id"].to_numpy()
    bucket = np.zeros((len(x), 4), np.int32)
    weights = np.zeros((len(x), 4), np.float32)
    similarity = np.zeros(len(x), np.float32)
    for c, support in centers.items():
        rows = np.flatnonzero((cat == c) & (ix >= 0))
        for begin in range(0, len(rows), 8192):
            part = rows[begin:begin+8192]
            raw = vectors[ix[part]].astype(np.float32)
            angle = unit(raw) @ support.T
            candidate = np.argpartition(angle, -4, axis=1)[:, -4:]
            values = np.take_along_axis(angle, candidate, axis=1)
            best = values.max(axis=1)
            prob = np.exp(16 * (values - best[:, None]))
            bucket[part] = c * BOOK_SIZE + candidate
            weights[part] = (prob / prob.sum(axis=1, keepdims=True)) * raw.any(1)[:, None]
            similarity[part] = best
    return bucket, weights, similarity


def shuffled_residual(rows, cell, p0, residual):
    day = rows["timestamp"].to_numpy() // 86400
    # Keep calendar day, category, position, terminal mode, and a close baseline propensity.
    strata = (((day * (64 * 7 * 2)) + cell // 27) * 12
              + np.digitize(np.log(np.maximum(p0, 1e-8)), np.linspace(-7, -1, 11)))
    rng = np.random.default_rng(SEED)
    ordering = np.lexsort((rng.random(len(strata)), strata))
    first = np.r_[0, 1 + np.flatnonzero(np.diff(strata[ordering]))]
    sizes = np.diff(np.r_[first, len(strata)])
    donor = np.roll(ordering, -1)
    donor[first + sizes - 1] = ordering[first]
    out = np.empty_like(residual)
    out[ordering] = residual[donor]
    return out, float(np.mean(ordering != donor))


def fit_market(encoding, p0, residual, shuffle):
    code, weight, _ = encoding

    def gather(values):
        weighted = (values[:, None] * weight).reshape(-1)
        return np.bincount(code.reshape(-1), weights=weighted, minlength=64 * BOOK_SIZE)

    exposure = gather(np.ones(len(p0), np.float32))
    expected = gather(p0)
    actual = gather(residual)
    placebo = gather(shuffle)
    category = (actual.reshape(64, -1).sum(1)
                / (expected.reshape(64, -1).sum(1) + 8.0))
    dense = np.log1p(exposure).reshape(64, -1)
    group_size = (exposure.reshape(64, -1) > 0).sum(1).clip(1)
    dense -= dense.sum(axis=1, keepdims=True) / group_size[:, None]
    return dense.reshape(-1), category, actual / (expected + 8), placebo / (expected + 8)


def map_market(rows, encoding, market):
    code, weight, similarity = encoding
    density, category, true, placebo = market
    available = weight.sum(1) > 0
    a = (true[code] * weight).sum(1)
    b = (placebo[code] * weight).sum(1)
    features = np.column_stack((available, similarity, category[rows["category_id"].to_numpy()],
                                (density[code] * weight).sum(1), a, b)).astype(np.float32)
    return features


def production_probe(x, sizes, p0, features, donor):
    ids = x["item_id"].to_numpy()
    target = x["target"].to_numpy()
    cold = ~np.isin(ids, donor)
    available = features[:, 0].astype(bool) & cold
    positive = normalize_by_feed(target.astype(np.float32), sizes)
    reference = {}
    residual = positive - p0
    for arm, s in (("true", features[:, -2]), ("shuffle", features[:, -1])):
        reference[arm] = {
            "weighted_residual_covariance": float(np.mean((residual * s)[available])),
            "score_sd": float(s[available].std()),
        }
    mask = available & (features[:, -2] != features[:, -1])
    results = {"feeds": len(sizes), "rows": len(x), "cold_covered": int(available.sum()),
               "cold_positive_covered": int(target[available].sum()), "diagnostics": reference}
    for arm, s in (("static_category", features[:, 2]), ("true", features[:, -2]), ("shuffle", features[:, -1])):
        candidate = normalize_by_feed(p0 * np.exp(np.where(mask, s, 0)), sizes)
        loss = -np.add.reduceat(positive * np.log(candidate.clip(1e-12)), starts(sizes)).mean()
        results.setdefault("predictive_listnet", {})[arm] = float(loss)
    results["predictive_listnet"]["offset"] = float(
        -np.add.reduceat(positive * np.log(p0.clip(1e-12)), starts(sizes)).mean())
    return results


def randomized_probe(val, features):
    feed, item, user, ts, y = (val[k].to_numpy() for k in (*KEYS, "user_id", "timestamp", "target"))
    fit = ts <= FIT_END
    old = load_scores(val.filter(pl.Series(fit)), True)
    hold = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    assert hold.select(*KEYS, "target").equals(val.filter(pl.Series(~fit)).select(*KEYS, "target"))
    q0 = np.column_stack([ordinal(feed[fit], item[fit], x) for x in old.T]).mean(1)
    _, sizes0 = np.unique(feed[fit], return_counts=True)
    _, s1, sizes1 = np.unique(feed[~fit], return_index=True, return_counts=True)
    q = np.empty(len(val), dtype=np.float32)
    q[fit] = 4 * q0 / np.repeat(sizes0, sizes0)
    q[~fit] = 4 * hold["score"].to_numpy() / np.repeat(sizes1, sizes1)
    exact = pl.read_parquet(COUNTS, columns=["item_id", "views"]).sort("item_id")
    exact_views = apply_effect(item, exact["item_id"].to_numpy(), exact["views"].to_numpy())
    available = (exact_views == 0) & features[:, 0].astype(bool)
    ranks = {"r02": hold["score"].to_numpy()}
    design = np.column_stack((q, available, features[:, 1:4] * available[:, None])).astype(np.float32)
    for arm, design_x in (("geometry_control", design),
                          ("true", np.column_stack((design, features[:, -2] * available))),
                          ("shuffle", np.column_stack((design, features[:, -1] * available)))):
        x = design_x / design_x[fit].std(0).clip(.025)
        params = fit_logit(x[fit], starts(sizes0), sizes0, y[fit])
        ranks[arm] = ordinal(feed[~fit], item[~fit], x[~fit] @ params)
    scores = {arm: per_feed_ndcg(feed[~fit], y[~fit], ranks_arm)[1] for arm, ranks_arm in ranks.items()}
    clusters = np.where(user[~fit][s1] > 0, user[~fit][s1], -feed[~fit][s1].astype(np.int64) - 1)
    output = {}
    for arm, mask in (("early", ts[~fit][s1] <= TUNE_END), ("late", ts[~fit][s1] > TUNE_END)):
        rows = np.repeat(mask, sizes1)
        cold = rows & available[~fit]
        scored = {name: float(values[mask].mean()) for name, values in scores.items()}
        pair = {j: paired_statistics((scores["true"] - scores[j])[mask], clusters[mask])
                for j in ("geometry_control", "shuffle", "r02")}
        output[arm] = {"feeds": int(mask.sum()), "rows": int(rows.sum()),
                       "cold_covered_rows": int(cold.sum()), "cold_covered_positives": int(y[~fit][cold].sum()),
                       "ndcg": scored, "true_comparisons": pair,
                       "proposal_oracle_vs_control": float(np.maximum(scores["true"] - scores["geometry_control"], 0)[mask].mean()),
                       "proposal_oracle_vs_r02": float(np.maximum(scores["true"] - scores["r02"], 0)[mask].mean())}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Destination JSON file")
    args = parser.parse_args()
    train_paths = sorted((TRAIN / "impressions").glob("*.parquet"))
    val_paths = sorted((VAL / "impressions").glob("*.parquet"))
    if len(train_paths) != 16 or len(val_paths) != 64:
        raise ValueError("Expected the original 16 production and 64 randomized parquet shards")
    sources = verify_sources(train_paths, val_paths)
    (train, cells, sizes, p0), (held, _, sizes_held, p_held) = collect(train_paths)
    assert train["timestamp"].max() < held["timestamp"].min()
    print(json.dumps({"fit_feeds": len(sizes), "fit_rows": len(train), "held_feeds": len(sizes_held)}), flush=True)
    pv = load_vectors(TRAIN)
    centers = vector_clusters(train, pv)
    enc = encode(train, pv, centers)
    residual = normalize_by_feed(train["target"].to_numpy().astype(np.float32), sizes) - p0
    placebo, permuted_fraction = shuffled_residual(train, cells, p0, residual)
    market = fit_market(enc, p0, residual, placebo)
    features = map_market(held, encode(held, pv, centers), market)
    production = production_probe(held, sizes_held, p_held, features, train["item_id"].unique().to_numpy())
    print(json.dumps(production), flush=True)
    fields = ["item_id", INDEX, "category_id", "target"]
    val = (pl.scan_parquet(val_paths)
           .select("feed_id", "user_id", "timestamp", *fields).explode(fields).sort(KEYS).collect())
    assert held["timestamp"].max() < val["timestamp"].min()
    features = map_market(val, encode(val, load_vectors(VAL), centers), market)
    randomized = randomized_probe(val, features)
    result = {"production_fit": {"feeds": len(sizes), "rows": len(train),
                                 "categories": len(centers), "placebo_permuted_fraction": permuted_fraction},
              "production": production, "randomized": randomized, "source_digests": sources}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(randomized), flush=True)


if __name__ == "__main__":
    main()
