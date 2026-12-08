"""Fixed comparison against three similar or three category-matched random items."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/leader_gap_20261118/errors"))
from analyze import FIT_END, TUNE_END, paired_bootstrap, sign_p, vectors


def feeds(raw, fields):
    for path in sorted((raw / "impressions").glob("*.parquet")):
        yield from pl.read_parquet(path, columns=fields).iter_rows(named=True)


def quantities(row, embeddings):
    emb, ok = vectors(np.asarray(row["item_id__embedding_idx"]), embeddings)
    u = np.asarray(row["user_embedding"], dtype=np.float32)
    cos = emb @ (u / max(1e-8, np.linalg.norm(u)))
    f = np.column_stack([np.asarray(row[f"f{i}"], dtype=np.float32) for i in range(1, 6)] + [cos])
    assert np.isfinite(f).all()
    return emb, ok & (np.linalg.norm(u) > 0), f


def midrank(values, eligible):
    result = np.zeros(len(values))
    if eligible.any():
        v = values[eligible]
        s = np.sort(v)
        result[eligible] = (np.searchsorted(s, v, side="left") + np.searchsorted(s, v, side="right")) / (2 * len(s)) - .5
    return result


def run(a):
    meta = json.loads((a.raw / "data.meta").read_text())
    emb = np.memmap(a.raw / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))
    fields = ["feed_id", "timestamp", "item_id", "category_id", "user_id", "target", "item_id__embedding_idx",
              "user_embedding"] + [f"f{i}" for i in range(1, 6)]
    directions, nfit = np.zeros(6), 0
    for row in feeds(a.raw, fields):
        if row["timestamp"] > FIT_END:
            continue
        y = np.asarray(row["target"], dtype=bool)
        _, ok, f = quantities(row, emb)
        if (ok & y).any() and (ok & ~y).any():
            directions += f[ok & y].mean(axis=0) - f[ok & ~y].mean(axis=0)
            nfit += 1
    assert nfit and (directions != 0).all()
    orient = np.sign(directions)
    base = pl.read_parquet(a.pred).sort("feed_id", "item_id")
    fids = base["feed_id"].to_numpy()
    k, beg, nn = np.unique(fids, return_index=True, return_counts=True)
    ranges = {i: slice(start, start+n) for i, start, n in zip(k, beg, nn)}
    ids, ys, rank = (base[i].to_numpy() for i in ["item_id", "target", "score"])
    result = []
    for row in feeds(a.raw, fields):
        if row["timestamp"] <= FIT_END:
            continue
        fid = row["feed_id"]
        sl = ranges[fid]
        items = np.asarray(row["item_id"])
        order = np.argsort(items)
        assert np.array_equal(items[order], ids[sl])
        y = np.asarray(row["target"])[order]
        assert np.array_equal(y, ys[sl])
        cat = np.asarray(row["category_id"])[order]
        e, ok, f = quantities(row, emb)
        e, ok, f = e[order], ok[order], f[order] * orient
        nearest = np.zeros(len(y))
        random = np.zeros(len(y))
        covered = np.zeros(len(y), dtype=bool)
        rng = np.random.default_rng(np.random.SeedSequence([73, int(fid)]))
        for c in np.unique(cat):
            ix = np.flatnonzero((cat == c) & ok)
            if len(ix) < 4:
                continue
            covered[ix] = True
            sim = e[ix] @ e[ix].T
            np.fill_diagonal(sim, -np.inf)
            # ix is ascending item_id; use stable sorting to resolve exact equal cosines.
            nearest_ix = ix[np.argsort(-sim, axis=1, kind="stable")[:, :3]]
            random_noise = rng.random(sim.shape)
            np.fill_diagonal(random_noise, np.inf)
            random_ix = ix[np.argsort(random_noise, axis=1)[:, :3]]
            for other, out in [(nearest_ix, nearest), (random_ix, random)]:
                diff = f[ix, None, :] - f[other]
                out[ix] = np.sign(diff).mean(axis=(1,2)) / 2
        ref = (rank[sl].astype(np.float64) - .5) / len(y)
        discount = 1 / np.log2(2 + np.arange(len(y)))
        ideal = discount[:y.sum()].sum()
        def ndcg(s):
            ix = np.lexsort((-ref, -s))
            return np.dot(discount, y[ix]) / ideal if ideal else 1.
        orig = ndcg(ref)
        actual = ndcg(ref + .05 * midrank(nearest, covered))
        placebo = ndcg(ref + .05 * midrank(random, covered))
        result.append((fid, row["user_id"] or -1-fid, row["timestamp"] <= TUNE_END, int(covered.sum()),
                       len(y), int(y[covered].sum()), int(y.sum()), orig, actual, placebo))
    records = pl.DataFrame(result, schema=["feed","user","tune","covered","n","covered_y","n_y","base","near","placebo"], orient="row")
    assert len(records) == records["feed"].n_unique() == 6880
    out = {"fit_contrast_feeds": nfit, "sign_f1_f2_f3_f4_f5_cos": orient.tolist(), "mean_fit_contrast": (directions/nfit).tolist(), "splits": {}}
    ps = []
    for label, tune in [("early", True), ("late", False)]:
        split = records.filter(pl.col("tune") == tune).sort("feed")
        d = {"feeds": split.height, "coverage_candidate_weighted": split["covered"].sum()/split["n"].sum(),
             "covered_positive_share": split["covered_y"].sum()/split["n_y"].sum(),
             "covered_feed_share": (split["covered"] > 0).mean(),
             "ndcg": {k: split[k].mean() for k in ["base","near","placebo"]}}
        for k in ["base", "placebo"]:
            delta = (split["near"] - split[k]).to_numpy()
            users = split["user"].to_numpy()
            stats = paired_bootstrap(delta, users)
            stats["p_one_sided"] = sign_p(delta, users)
            d["vs_"+k] = stats
            ps.append(stats["p_one_sided"])
        out["splits"][label] = d
    out["replication_with_placebo_unadjusted_p"] = max(ps)
    out["conservative_bonferroni_3_p"] = min(1.0, 3*max(ps))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("/tmp/avito-model-plan/real_val"))
    p.add_argument("--pred", type=Path, default=ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("substitute_results.json"))
    a = p.parse_args()
    a.out.write_text(json.dumps(run(a), indent=2) + "\n")
