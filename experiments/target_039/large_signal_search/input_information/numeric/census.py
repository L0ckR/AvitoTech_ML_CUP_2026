"""Measure changes in value, within-feed order, and distinctiveness in deployed 33-column tensors."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from item_priors import add_item_priors
from experiments.target_039.position_permutation.refit import train as native
from experiments.target_039.large_signal_search.sequential_transducer.context_readout.fit import make_baseline
from experiments.target_039.large_signal_search.target_guided_updates.evaluate import (
    FIT_END,
    TUNE_END,
    components,
    assess,
)
from experiments.target_039.large_signal_search.production_budget_audit.forward.replay import digest

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-input-numeric")
R02 = Path("/tmp/avito-fulltrain/results/train-r02")


def save(name, info):
    p = HERE / (name + ".json")
    t = p.with_suffix(".partial.json")
    t.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    t.replace(p)


def collided(raw, encoded, f):
    """Rows with exact source inequalities inside a same-feed, same-encoded group."""
    a = np.lexsort((raw, *encoded, f))
    v = raw[a]
    distinct = np.diff(f[a]) != 0
    for x in encoded:
        distinct |= x[a][1:] != x[a][:-1]
    st = np.r_[0, np.flatnonzero(distinct) + 1]
    n = np.diff(np.r_[st, len(a)])
    multi = v[st] != v[st + n - 1]
    out = np.zeros(len(f), bool)
    out[a] = np.repeat(multi, n)
    return out


def oracle(mask, b, y, f, i):
    original = assess(b, f, i, y)
    owned = b.copy()
    owned[mask & (y > 0)] = b.max() + 50
    owned[mask & (y == 0)] = b.min() - 50
    allslots = assess(owned, f, i, y)
    rank = original["rank"]
    st, n = components(f)
    # Reorder only previously occupied supported slots when measuring a tie-break ceiling.
    group = f.astype("i8") * 2 + mask
    a = np.lexsort((i, rank, group))
    q = np.lexsort((i, rank, -y.astype("i4"), group))
    r = b.copy()
    take = mask[q]
    r[q[take]] = b[a[take]]
    tied = assess(r, f, i, y)
    return dict(
        rows=int(mask.sum()),
        positives=int(y[mask].sum()),
        feeds=int(np.unique(f[mask]).size),
        ideal_move_to_extremes=float((allslots["ndcg"] - original["ndcg"]).mean()),
        ideal_order_within_existing_slots=float((tied["ndcg"] - original["ndcg"]).mean()),
    )


def build():
    WORK.mkdir(exist_ok=True)
    d, b, fit, _ = make_baseline()
    f, i, y, t, cal = (d[k] for k in ["f", "i", "y", "t", "prior"])
    data = pl.read_parquet(str(native.FEATURES / "val/*.parquet")).sort("feed_id", "item_id")
    matrix = add_item_priors(data, pl.read_parquet(native.PRIOR))
    raw = (
        pl.scan_parquet(str(native.VAL / "impressions/*.parquet"))
        .select("feed_id", "item_id", "category_id", *[f"f{i}" for i in range(1, 6)])
        .explode("item_id", "category_id", *[f"f{i}" for i in range(1, 6)])
        .sort("feed_id", "item_id")
        .collect()
    )
    assert (
        raw.equals(data.select(raw.columns))
        and np.array_equal(matrix["feed_id"], f)
        and np.array_equal(matrix["item_id"], i)
    )
    s = native.load_state(666)
    stats = s["normalization"]
    names = s["feature_names"]
    for seed in [42, 2026]:
        assert native.load_state(seed)["normalization"] == stats
    v = matrix.select(names).to_numpy().astype("f4")
    nan = (~np.isfinite(v)).sum(0)
    clean = np.nan_to_num(v, nan=0, posinf=0, neginf=0)
    mu = np.array(stats["mean"], "f4")
    sd = np.array(stats["scale"], "f4")
    fit_norm = t <= FIT_END
    assert len(np.unique(f[fit_norm])) == 7543
    calc_mean = clean[fit_norm].mean(0, dtype="f8")
    calc_std = np.maximum(clean[fit_norm].std(0, dtype="f8"), 1e-6)
    mean_err = np.max(abs(calc_mean - stats["mean"]))
    std_err = np.max(abs(calc_std - stats["scale"]))
    std = (clean - mu) / sd
    obs = np.clip(std, -10, 10)
    raw1 = names.index("item_engagement")
    j_hist = names.index("item_log_history_users")
    bad = np.abs(std) > 10
    lost = bad[:, raw1] | bad[:, j_hist]
    out = {}
    keys = {}
    for j, k in enumerate(names):
        x = clean[:, j]
        z = obs[:, j]
        same_f32 = collided(x, [z], f)
        same_train = collided(x, [z.astype("f2")], f)
        info = dict(
            input_dtype=str(matrix[k].dtype),
            nonfinite=int(nan[j]),
            raw_unique=len(np.unique(x)),
            raw_min=float(x.min()),
            raw_max=float(x.max()),
            lower_saturated_rows=int((std[:, j] < -10).sum()),
            upper_saturated_rows=int((std[:, j] > 10).sum()),
            upper_tail_distinct_values=len(np.unique(x[std[:, j] > 10])),
            colliding_in_feed_fp32=int(same_f32.sum()),
            colliding_in_feed_fp16=int(same_train.sum()),
        )
        if k in ["f1", "f2", "f3", "f4", "f5", "embedding_dot", "embedding_cosine"]:
            col = [names.index(n) for n in [k, k + "_feed_rank", k + "_feed_diff"]]
            info.update(
                joint_base_rank_diff_fp32=int(collided(x, [obs[:, a] for a in col], f).sum()),
                joint_base_rank_diff_fp16=int(collided(x, [obs[:, a].astype("f2") for a in col], f).sum()),
            )
        out[k] = info
    masks = dict(fit=fit, prior=cal, early=(t > FIT_END) & (t <= TUNE_END), late=t > TUNE_END)
    heads = {}
    for label, m in masks.items():
        heads[label] = oracle(lost[m], b[m], y[m], f[m], i[m])
        for label2, col in [("clip_engagement", raw1), ("clip_history", j_hist)]:
            heads[label][label2] = oracle(bad[m, col], b[m], y[m], f[m], i[m])
    keys = dict(
        raw=np.ascontiguousarray(clean[:, :5]),
        engagement=std[:, raw1],
        audience=std[:, j_hist],
        views=clean[:, names.index("item_log_views")],
        cat=raw["category_id"].to_numpy(),
        feed=f,
        item=i,
    )
    np.savez(WORK / "numeric.npz", **keys)
    pdiff = {}
    # Distinct train sample includes eight separate supplier shards without consuming full validation memory.
    from experiments.target_039.large_signal_search.production_budget_audit.stage import inventory

    _, _, eight, _, _ = inventory()
    available = sorted((native.FEATURES / "train").glob("*.parquet"))
    native_pr = pl.read_parquet(native.PRIOR)
    selected = sorted(
        (p for p in available if int(p.name.split("-")[1]) not in eight),
        key=lambda p: int(p.name.split("-")[1]),
    )
    chosen = selected[:: max(1, len(selected) // 8)][:8]
    for path in chosen:
        r = add_item_priors(pl.read_parquet(path), native_pr)
        a = r.select(names).to_numpy().astype("f4")
        zz = (np.nan_to_num(a, nan=0, posinf=0, neginf=0) - mu) / sd
        for j, name in enumerate(names):
            counts = pdiff.setdefault(name, [0, 0, 0])
            counts[0] += len(a)
            counts[1] += int((~np.isfinite(a[:, j])).sum())
            counts[2] += int((np.abs(zz[:, j]) > 10).sum())
    save(
        "census",
        dict(
            seeds_share_normalization=[42, 666, 2026],
            original_checkpoint_sha=digest(native.TEACHER / "seed-666/model.pt"),
            inputs=33,
            normalized_fit_feeds=len(np.unique(f[fit_norm])),
            normalized_fit_rows=int(fit_norm.sum()),
            raw_val_candidates=len(f),
            raw_mismatch_numeric_columns=0,
            maximum_reconstructed_mean_error=float(mean_err),
            maximum_reconstructed_std_error=float(std_err),
            validation=out,
            tail_oracles=heads,
            production_prepared_sample=[p.name for p in chosen],
            production_sample_counts_fields_rows_nonfinite_saturated=pdiff,
            donor_prior_table=digest(native.PRIOR),
            prior_eight_shards=eight,
        ),
    )
    print("ORACLES", heads, flush=True)


if __name__ == "__main__":
    build()
