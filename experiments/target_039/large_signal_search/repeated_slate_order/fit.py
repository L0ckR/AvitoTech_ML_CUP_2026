"""Cross-fit a production rank predictor and permute its residuals within matched exposures of each exact ID."""

import json
import numpy as np
import polars as pl
import lightgbm as lgb
from .stage import WORK, HERE, FEATURE

DTYPE = np.dtype(
    [("doc", "i4"), ("actual", "f4"), ("mu", "f4"), ("usual", "f4"), ("permuted", "f4")]
)


def main():
    files = sorted((WORK / "parts").glob("*.parquet"))
    assert len(files) == 512
    sample = pl.concat(
        [pl.read_parquet(f).filter(pl.col("doc") % 29 < 2) for f in files]
    )
    settings = dict(
        objective="regression",
        num_leaves=40,
        max_bin=96,
        learning_rate=0.1,
        min_data_in_leaf=220,
        num_threads=3,
        verbosity=-1,
        force_col_wise=True,
    )
    fit_sizes = []
    for h in [0, 1]:
        tr = sample.filter(pl.col("doc") % 2 != h)
        fit_sizes.append(len(tr))
        m = lgb.train(
            settings,
            lgb.Dataset(
                tr.select(FEATURE).to_numpy().astype("f4"),
                label=tr["priority"].to_numpy(),
                categorical_feature=[0],
            ),
            num_boost_round=80,
        )
        m.save_model(str(WORK / f"policy-{h}.txt"))
    del sample, tr
    models = [lgb.Booster(model_file=str(WORK / f"policy-{h}.txt")) for h in range(2)]
    sets = []
    for f in files:
        frame = pl.read_parquet(f)
        d = frame["doc"].to_numpy()
        x = frame.select(FEATURE).to_numpy().astype("f4")
        mu = np.zeros(len(d), "f4")
        for h, m in enumerate(models):
            ok = d % 2 == h
            mu[ok] = m.predict(x[ok], num_threads=3)
        sets.append(
            frame.select("term", "doc", "timestamp", "priority").with_columns(
                pl.Series("mu", mu)
            )
        )
    df = pl.concat(sets).sort("term", "doc")
    del sets
    terms = np.load("/tmp/avito-shared-assortment/terms.npy")
    t = df["term"].to_numpy()
    doc = df["doc"].to_numpy()
    mu = df["mu"].to_numpy()
    r = df["priority"].to_numpy()
    assert not ((t[1:] == t[:-1]) & (doc[1:] == doc[:-1])).any()
    n = len(terms)
    err = r - mu
    par = doc % 2
    groups = 2 * t + par
    freq = np.bincount(groups, minlength=2 * n).reshape(-1, 2)
    sums = np.bincount(groups, weights=err, minlength=2 * n).reshape(-1, 2)
    cross = (sums / (freq + 5)).astype("f4")
    bias = cross[t, 1 - par]
    hist_mean = (sums.sum(1) / (freq.sum(1) + 5)).astype("f4")
    # Sort and permute only among the same observable, with no timestamps or labels from any query.
    era = (
        (df["timestamp"].to_numpy().astype("i8") - int(df["timestamp"].min()))
        // (3 * 86400)
    ).clip(0, 7)
    bin_ = (mu * 6).astype("i4").clip(0, 5)
    g = (t.astype("i8") * 8 + era) * 6 + bin_
    idx = np.argsort(g, kind="stable")
    sg = g[idx]
    rng = np.random.default_rng(59371)
    dest = idx[np.lexsort((rng.random(len(g)), sg))]
    swap = np.empty_like(idx)
    swap[idx] = dest
    assert np.array_equal(g[swap], g)
    # Preserve each donor impression's expected rank, reassign the unexpected part only.
    sr = mu + err[swap]
    counts = freq.sum(1)
    off = np.r_[0, np.cumsum(counts)].astype("i4")
    rec = np.empty(len(t), dtype=DTYPE)
    rec["doc"] = doc
    rec["actual"] = r
    rec["mu"] = mu
    rec["usual"] = mu + bias
    rec["permuted"] = sr
    rec.tofile(WORK / "postings.bin")
    off.tofile(WORK / "offset.bin")
    q = pl.read_parquet(WORK / "query.parquet")
    qterm = q["term"].to_numpy()
    x = q.select(FEATURE).to_numpy().astype("f4")
    qmu = np.mean([m.predict(x, num_threads=3) for m in models], 0).astype("f4")
    own = np.where(qterm >= 0, hist_mean[qterm.clip(0)], 0.0)
    keys = np.c_[q["q"], qterm].astype("i4")
    keys.tofile(WORK / "query.bin")
    np.save(
        WORK / "prior.npy",
        np.column_stack(
            (qmu, own, np.log1p(np.where(qterm >= 0, counts[qterm.clip(0)], 0)))
        ).astype("f4"),
    )
    stats = dict(
        scored_historical_rows=len(df),
        rank_teacher_fit_rows=fit_sizes,
        doc_count=df["doc"].n_unique(),
        count_permutation_changed=int((swap != np.arange(len(swap))).sum()),
        changed_priority=int((abs(sr - r) > 1e-6).sum()),
        crossfit_rmse=float(np.sqrt(np.mean(err**2))),
        historical_id_rmse=float(np.sqrt(np.mean((err - bias) ** 2))),
        common_rank_std=float(np.std(r)),
        prior_corr=float(np.corrcoef(mu[::19], r[::19])[0, 1]),
    )
    (HERE / "teacher.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    main()
