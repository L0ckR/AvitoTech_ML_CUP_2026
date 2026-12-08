"""Transport item f4 snapshots to the current feed and compare its history profiles."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import spearmanr

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg, verify_official_labels
from experiments.target_039.new_signal.positive_regimes import design, load_frame
from experiments.target_039.history_f4_clock.clock_data import CLOCK, HIST, MANIFEST, former_values, old_item_values
from experiments.target_039.population_actions.measure import FULL, SID, shuffled_index
from experiments.target_039.production_policy_distillation.measure import COMMON
from experiments.target_039.retrieval.measure import FIT_END, R02, TUNE_END, VAL
from experiments.target_039.strong_supervision.measure import objective
from experiments.target_039.temporal_f4.production_probe import nonlinear_f4

KEYS = ("feed_id", "item_id")
ARMS = ("base", "stale", "constant", "transport", "profile_control")


def collect_payload(frame, layout, references):
    raw = pl.read_parquet(sorted((VAL / "impressions").glob("*.parquet")),
                          columns=["feed_id", "item_id", "f4", "f5", *HIST]).sort("feed_id")
    raw_candidates = raw.select("feed_id", "item_id", "f4", "f5").explode("item_id", "f4", "f5").sort(*KEYS)
    if not frame.select(KEYS).equals(raw_candidates.select(KEYS)):
        raise ValueError("Randomized signals and labels do not align")
    np.testing.assert_array_equal(raw["feed_id"].to_numpy(), layout["feed_ids"])
    previous = []
    weights = []
    categories = []
    cover = []
    for history_items, history_categories in raw.select(HIST).iter_rows():
        ids = np.asarray(history_items[:128], dtype=np.int64)
        cat = np.asarray(history_categories[:128], dtype=np.int64)
        known = np.flatnonzero(ids > 0)
        _, keep = np.unique(ids[known], return_index=True)
        chosen = np.sort(known[keep])
        f4, times, visible = former_values(references, ids[chosen])
        present = chosen[visible]
        previous.append(np.column_stack((f4[visible], times[visible])))
        weights.append(np.exp2(-present / 24.))
        categories.append(cat[present])
        cover.append(len(present))
    return raw_candidates, previous, weights, categories, np.asarray(cover)


def compat(candidate, candidate_category, values, weight, categories):
    n = len(candidate)
    if not len(values):
        return np.zeros((n, 4), dtype=np.float32), np.zeros(n, dtype=np.float32)
    gap = candidate[:, None] - values
    similarity = np.exp(-0.5 * (gap / 0.10)**2)
    matching = candidate_category[:, None] == categories
    same = matching * weight
    strict_mass = same.sum(axis=1)
    globalmean = gap @ weight / weight.sum()
    globalkernel = similarity @ weight / weight.sum()
    category_mean = ((gap * same).sum(axis=1) + globalmean) / (strict_mass + 1.)
    category_kernel = ((similarity * same).sum(axis=1) + globalkernel) / (strict_mass + 1.)
    return np.column_stack((globalmean, globalkernel, category_mean, category_kernel)).astype(np.float32), strict_mass


def construct_context(frame, layout, raw, snapshots, weights, categories, cover, clock, fit_or_held):
    sample_map = np.arange(len(snapshots))
    largest = np.asarray([np.bincount(c, minlength=64).argmax() if len(c) else 0 for c in categories])
    mix_bins = np.searchsorted([1, 2, 4, 8, 16, 32], cover)
    wave = np.searchsorted([FIT_END, TUNE_END], layout["times"], side="left")
    donors = shuffled_index((wave*64 + largest)*7 + mix_bins, fit_or_held & (cover > 0))
    users = layout["users"]
    same_user = (users > 0) & (users == users[donors])
    donors[same_user] = sample_map[same_user]
    f4 = raw["f4"].to_numpy()
    cats = frame["category_id"].to_numpy()
    out = {name: np.zeros((len(frame), 4), dtype=np.float32) for name in ARMS[1:]}
    mass = np.zeros(len(frame), dtype=np.float32)
    lo, hi = clock["output_clip"]
    for ix, (start, length) in enumerate(zip(layout["starts"], layout["groups"], strict=True)):
        j = donors[ix]
        f0, timestamp = snapshots[ix].T
        q0, donor_t = snapshots[j].T
        t = layout["times"][ix]
        elapsed = (t - timestamp) / 86400.
        changed = nonlinear_f4(f0, elapsed, clock) if len(f0) else f0
        donor_corrected = nonlinear_f4(q0, (t - donor_t) / 86400., clock) if len(q0) else q0
        rows = slice(start, start + length)
        for name, values, reference in (("stale", f0, ix),
              ("constant", np.clip(f0 + elapsed * clock["global_constant_daily_shift"], lo, hi), ix),
              ("transport", changed, ix), ("profile_control", donor_corrected, j)):
            out[name][rows], strict = compat(f4[rows], cats[rows], values, weights[reference], categories[reference])
            if name == "transport":
                mass[rows] = strict
    return out, mass, donors != sample_map


def evidence(layout, raw, references, full, clock):
    id_values, birth, last = (full[k].to_numpy() for k in ("item_id", "first_seen", "last_seen"))
    number = {"items": len(full), "prior_first_seen_spearman": float(spearmanr(id_values, birth).statistic),
              "prior_last_seen_spearman": float(spearmanr(id_values, last).statistic)}
    _, item = layout["keys"]
    f, t, known = former_values(references, item)
    true = raw["f4"].to_numpy()
    stamp = layout["times"][layout["row_group"]]
    waves = {}
    rng = np.random.default_rng(20261119)
    for name, take in (("early", (stamp > FIT_END) & (stamp <= TUNE_END)), ("late", stamp > TUNE_END)):
        ix = np.flatnonzero(take & known & np.isfinite(true))
        since = (stamp[ix] - t[ix]) / 86400.
        if since.min() <= 0:
            raise ValueError("Nonpositive lag in the transported snapshot witness")
        old = f[ix]
        lo, hi = clock["output_clip"]
        preds = {"stale": old, "constant": np.clip(old + since * clock["global_constant_daily_shift"], lo, hi),
                 "transport": nonlinear_f4(old, since, clock)}
        dist = {k: np.abs(v - true[ix]) for k,v in preds.items()}
        _, inv = np.unique(item[ix], return_inverse=True)
        delta = np.bincount(inv, weights=dist["transport"]-dist["constant"])
        count = np.bincount(inv)
        boot = np.empty(750)
        for i in range(len(boot)):
            sampled = rng.integers(len(count), size=len(count))
            boot[i] = delta[sampled].sum()/count[sampled].sum()
        waves[name] = {"candidate_examples": len(ix), "items": len(delta), "median_days": float(np.median(since)),
                       "mae": {k: float(v.mean()) for k,v in dist.items()},
                       "delta_vs_constant_ci95": np.quantile(boot, [.025,.975]).tolist()}
    return number, waves


def assess(frame, layout, raw, references, clock, history, full):
    times, users = layout["times"], layout["users"]
    hold = times > FIT_END
    fit = ~hold & ((users <= 0) | ~np.isin(users, users[hold & (users > 0)]))
    feed, item = layout["keys"]
    size, group, labels = layout["groups"], layout["row_group"], layout["candidate_labels"]
    selected, kept = fit[group], hold[group]
    extras, mass, donor = construct_context(frame, layout, raw, *history, clock, fit | hold)
    count = np.asarray(history[-1])
    p_known = np.isin(item, full["item_id"].to_numpy())
    common = np.column_stack((layout["matrix"], raw["f4"].to_numpy(), raw["f5"].to_numpy(),
                              np.log1p(count[group]), np.log1p(mass), p_known, (times[group]-FIT_END)/86400.)).astype(np.float32)
    old = layout["exact_r02"]
    official = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(*KEYS)
    verify_official_labels(official, VAL)
    rows = frame.filter(kept).select(*KEYS, "target").cast(official.select(*KEYS, "target").schema)
    if not rows.equals(official.select(*KEYS, "target")) or (len(rows), fit.sum()) != (662210,7533):
        raise ValueError("Randomized fit or held labels changed")
    np.testing.assert_array_equal(old[kept], official["score"].to_numpy())
    r, f, i, y = old[kept], feed[kept], item[kept], labels[kept]
    r02 = per_feed_ndcg(f, y, r)[1]
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(layout["feed_ids"][hold], sid["feed_id"].to_numpy())
    np.testing.assert_allclose(r02, sid["r02"].to_numpy(), atol=1e-12, rtol=0)
    middle = (size[hold]>=51)&(size[hold]<=119)
    incumbent = np.where(middle, sid["deployment_behavioral"].to_numpy(), r02)
    scores = {"r02": r02, "incumbent": incumbent}
    widths = size[fit]
    starts = np.r_[0, widths.cumsum()[:-1]]
    label = labels[selected]
    target = label / np.repeat(np.add.reduceat(label, starts), widths)
    anchor = (4.*(old-0.5) / size[group]).astype(np.float64)
    params = dict(COMMON, objective=objective(anchor[selected], target, starts, widths), num_leaves=15,
                  min_data_in_leaf=256, learning_rate=0.035, lambda_l2=6., max_bin=63)
    score_only_cold = {}
    for name in ARMS:
        x = common if name == "base" else np.column_stack((common, extras[name]))
        data = lgb.Dataset(x[selected], np.zeros(int(selected.sum()), dtype=np.float32))
        model = lgb.train(params, data, num_boost_round=64)
        score = anchor[kept] + model.predict(x[kept], num_threads=COMMON["num_threads"])
        rank = ordinal(f, i, score)
        scores[name] = per_feed_ndcg(f,y,rank)[1]
        blended = per_feed_ndcg(f,y,ordinal(f,i,3*r+rank))[1]
        scores[f"sid_{name}"] = np.where(middle,incumbent,blended)
        score_only_cold[name] = score
        print(json.dumps({"arm": name, "fit_feeds": int(fit.sum())}), flush=True)
    held_width = size[hold]
    held_starts = np.r_[0, held_width.cumsum()[:-1]]
    cold_rows = ~p_known[kept] & (count[group][kept] > 0)
    n_cold = np.add.reduceat(cold_rows, held_starts).clip(1)
    common_score = score_only_cold["base"]
    common_rank = ordinal(f, i, common_score)
    for name, score in score_only_cold.items():
        correction = score - common_score
        center = np.add.reduceat(np.where(cold_rows, correction, 0.), held_starts) / n_cold
        centered = correction - np.repeat(center, held_width)
        within = common_score + np.where(cold_rows, centered, 0.)
        scores[f"cold_{name}"] = per_feed_ndcg(f, y, ordinal(f, i, within))[1]
        cold_rank = common_rank.copy()
        for start, width in zip(held_starts, held_width, strict=True):
            after = start + width
            subset = np.flatnonzero(cold_rows[start:after]) + start
            order = subset[np.lexsort((-i[subset].astype(np.int64), score[subset]))]
            cold_rank[order] = np.sort(common_rank[subset])
        scores[f"cold_slots_{name}"] = per_feed_ndcg(f, y, cold_rank)[1]
    np.testing.assert_array_equal(scores["base"], scores["cold_slots_base"])
    contrasts = (("transport","base"),("transport","constant"),("transport","stale"),
                 ("transport","profile_control"),("transport","r02"),("cold_transport","base"),
                 ("cold_transport","cold_constant"),("sid_transport","sid_constant"),
                 ("cold_slots_transport","base"),("cold_slots_transport","cold_slots_constant"),
                 ("sid_transport","sid_profile_control"),("sid_transport","incumbent"))
    first = times[hold] <= TUNE_END
    waves = {}
    for name, mask in (("early", first), ("late", ~first)):
        candidate_mask = np.repeat(mask, size[hold])
        available = (count[group][kept] > 0) & candidate_mask
        waves[name] = {"feeds": int(mask.sum()), "profile_feeds": int((mask & (count[hold] > 0)).sum()),
                       "swapped_feeds": int((mask & donor[hold]).sum()), "cold_rows": int((candidate_mask & ~p_known[kept]).sum()),
                       "cold_rows_with_profile": int((available & ~p_known[kept]).sum()),
                       "positive_rows_with_profile": int((available & (y>0)).sum()),
                       "ndcg": {k: float(v[mask].mean()) for k,v in scores.items()},
                       "paired": {f"{a}_vs_{b}": paired_bootstrap((scores[a]-scores[b])[mask], users[hold][mask])
                                  for a,b in contrasts}}
    return waves


def run():
    record = json.loads(MANIFEST.read_text())
    if len(record)!=62:
        raise ValueError("Expected 62 verified official raw production shards")
    frame, archived = load_frame()
    layout = design(frame, archived)
    old = old_item_values(layout["keys"], [Path(p["path"]) for _,p in sorted(record.items())])
    if not len(old):
        raise ValueError("No earlier history or candidate f4 measurements")
    clock = json.loads(CLOCK.read_text())
    raw, *history = collect_payload(frame, layout, old)
    full = pl.read_parquet(FULL, columns=["item_id", "first_seen", "last_seen"])
    id_audit, witness = evidence(layout, raw, old, full, clock)
    print(json.dumps({"observed_items": len(old), "id_audit": id_audit, "witness": witness}),flush=True)
    return {"raw_shards": {name: p["crc32"] for name,p in sorted(record.items())}, "clock_sha256": digest(CLOCK),
            "observed_items": len(old), "id_audit": id_audit, "witness": witness,
            "validation": assess(frame,layout,raw,old,clock,history,full)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False)+"\n")
