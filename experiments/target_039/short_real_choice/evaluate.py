"""Evaluate one eligible leader swap per short feed using a threshold fixed on OOF fit scores."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import digest, per_feed_ndcg
from evaluate import ranking_metrics


PAIR_HASH = "2ef31b216a8735294179721fff885b4675eaf69959b7867b6d118ef3ecf58ff5"
KEYS = ["feed_id", "leader_id", "challenger_id"]
QUANTILE = 0.90
REPEATS = 5000
SEED = 20261117
WAVES = ((1, "early"), (2, "late"))


def bootstrap_ratio(numerator, denominator, clusters):
    """Ratio of sums, resampling whole user clusters with their shared choices."""
    numerator, denominator = np.asarray(numerator), np.asarray(denominator)
    if not denominator.sum():
        return {"value": None, "ci95": None, "denominator": 0}
    inverse = np.unique(clusters, return_inverse=True)[1]
    ns = np.bincount(inverse, weights=numerator)
    ds = np.bincount(inverse, weights=denominator)
    rng = np.random.default_rng(SEED)
    statistics = []
    for start in range(0, REPEATS, 64):
        sample = rng.integers(0, len(ns), size=(min(64, REPEATS - start), len(ns)))
        den = ds[sample].sum(axis=1)
        valid = den > 0
        statistics.extend((ns[sample].sum(axis=1)[valid] / den[valid]).tolist())
    ci = np.quantile(statistics, [0.025, 0.975]).tolist() if statistics else None
    return {"value": float(numerator.sum() / denominator.sum()), "ci95": ci,
            "denominator": int(denominator.sum())}


def best_pair(owner, challenger_items, score):
    order = np.lexsort((challenger_items, -score, owner))
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(owner[order]))]
    return order[starts]


def score_array(frame, name):
    if name not in frame.columns or not frame.schema[name].is_numeric():
        raise ValueError(f"Missing numeric signed score {name!r}")
    score = frame[name].to_numpy().astype(float)
    if not np.isfinite(score).all():
        raise ValueError(f"Every original pair needs a finite score in {name!r}")
    return score


def evaluate(pairs_path, predictions, output, names, primary):
    if len(set(names)) != len(names) or primary not in names:
        raise ValueError("Provide distinct score names, including the primary score")
    if digest(pairs_path) != PAIR_HASH:
        raise ValueError("Frozen pairs differ from the short-feed pilot")
    with np.load(pairs_path, allow_pickle=False) as snapshot:
        d = dict(snapshot)
    owner, first, other = d["owner"], d["first"], d["other"]
    ids, y, item = d["ids"], d["y"], d["item"]
    if not np.array_equal(np.unique(owner), np.arange(len(ids))):
        raise ValueError("Expected a nonempty set of proposals per feed")
    keys = pl.DataFrame(dict(zip(KEYS, (ids[owner], item[first], item[other]))))
    inputs = pl.read_parquet(predictions)
    if len(inputs) != len(keys) or any(not inputs.schema[k].is_integer() for k in KEYS):
        raise ValueError("Need integer keys and one score for each frozen pair")
    frame = keys.join(inputs.select(*KEYS, *names).cast({k: keys.schema[k] for k in KEYS}),
                      on=KEYS, how="left", validate="1:1", maintain_order="left")
    leaders = first[np.unique(owner, return_index=True)[1]]
    if not np.array_equal(first, leaders[owner]):
        raise ValueError("A feed has multiple incumbents")
    n = len(ids)
    widths = np.bincount(owner, minlength=n)
    ones = np.ones(n, dtype=int)
    base_y = y[leaders]
    signed = y[other].astype(int) - y[first].astype(int)
    discordant = signed != 0
    actual_gain = signed * d["impact"] / d["ideal"][owner]
    base_ids, base_ndcg = per_feed_ndcg(d["feed"], y, d["base"])
    np.testing.assert_array_equal(base_ids, ids)
    np.testing.assert_array_equal(d["base"][leaders], d["widths"])
    np.testing.assert_array_equal(np.bincount(d["wave"]), [3116, 844, 2015])
    fit = d["wave"] == 0

    def summed(values):
        return np.bincount(owner, weights=values, minlength=n)

    pos_count = summed(y[other] == 1)
    fixable = (base_y == 0) & (pos_count > 0)
    by_r02 = best_pair(owner, item[other], d["base"][other])
    base_pair_correct = summed(signed < 0)
    informative = summed(discordant)
    pair_artifact = dict(wave=d["wave"][owner], leader_label=y[first], challenger_label=y[other],
                         discount_gap=d["impact"], realized_gain=actual_gain)
    feed_artifact = dict(feed_id=ids, wave=d["wave"], user_cluster=d["clusters"], incumbent_id=item[leaders],
                         incumbent_target=base_y, r02_ndcg=base_ndcg, positive_challengers=pos_count.astype(int))
    views = {}
    for name in names:
        score = score_array(frame, name)
        signed_best = best_pair(owner, item[other], score)
        realized_proxy = score * d["impact"]
        selected = best_pair(owner, item[other], realized_proxy)
        maximum = realized_proxy[selected]
        median = float(np.median(maximum[fit]))
        threshold = float(np.quantile(maximum[fit], QUANTILE))
        bound = max(threshold, 0.0)
        wins = 0.5 * (1.0 + np.sign(signed * score))
        signals = {
            "median": median, "threshold": threshold, "bound": bound, "confidence": maximum, "selected": selected,
            "pair_correct": summed(wins * discordant), "direction_correct": wins,
            "forced_top": y[other[signed_best]],
            "discounted_top": y[other[selected]],
            "decisions": {},
        }
        for mode, mask in (("high", maximum > bound), ("all_positive", maximum > 0),
                           ("fit_top_decile", maximum > threshold)):
            chosen = np.where(mask, other[selected], leaders)
            rank = d["base"].copy()
            a, b = leaders[mask], chosen[mask]
            rank[a], rank[b] = rank[b], rank[a]
            ids_check, ndcg = per_feed_ndcg(d["feed"], y, rank)
            np.testing.assert_array_equal(ids_check, ids)
            delta = ndcg - base_ndcg
            np.testing.assert_allclose(delta, np.where(mask, actual_gain[selected], 0.), rtol=0, atol=1e-12)
            for number, _ in WAVES:
                w = d["wave"] == number
                rw = np.repeat(w, d["widths"])
                full_score = ranking_metrics(d["feed"][rw], y[rw], rank[rw])["ndcg"]
                np.testing.assert_allclose(full_score, ndcg[w].mean(), rtol=0, atol=1e-12)
            signals["decisions"][mode] = {"mask": mask, "delta": delta, "winner": chosen}
            feed_artifact[f"{name}_{mode}_winner_id"] = item[chosen]
            feed_artifact[f"{name}_{mode}_delta"] = delta
            feed_artifact[f"{name}_{mode}_swap"] = mask
        views[name] = signals
        pair_artifact[f"{name}_expected_discounted"] = realized_proxy
        feed_artifact[f"{name}_confidence"] = maximum
        feed_artifact[f"{name}_confidence_band"] = np.where(maximum <= median, 0, np.where(maximum <= threshold, 1, 2))
        feed_artifact[f"{name}_candidate_id"] = item[other[selected]]
        feed_artifact[f"{name}_candidate_signed_best_id"] = item[other[signed_best]]

    report = {
        "primary_score": primary, "threshold_definition": "strictly greater than max(0, fit-OOF 90th percentile of best discounted difference per feed)",
        "fit_quantile": QUANTILE, "bootstrap": {"unit": "user_cluster", "draws": REPEATS, "seed": SEED},
        "pairs_sha256": PAIR_HASH, "input_predictions_sha256": digest(predictions),
        "fit_feeds": int(fit.sum()), "fit_thresholds": {}, "waves": {},
    }
    for name, view in views.items():
        report["fit_thresholds"][name] = {"median": view["median"], "quantile": view["threshold"], "effective": view["bound"],
                                          "fit_selected": int((fit & view["decisions"]["high"]["mask"]).sum())}
    for number, wave_name in WAVES:
        wave = d["wave"] == number
        count = int(wave.sum())
        def ratio(a, b):
            return bootstrap_ratio(np.asarray(a)[wave], np.asarray(b)[wave], d["clusters"][wave])
        report["waves"][wave_name] = result = {
            "feeds": count, "pairs": int(widths[wave].sum()), "r02_ndcg": float(base_ndcg[wave].mean()),
            "r02_top_positive": int(base_y[wave].sum()), "fixable_feeds": int(fixable[wave].sum()),
            "discordant_pairs": int(informative[wave].sum()), "scores": {}, "primary_vs_control": {},
        }
        for name, view in views.items():
            result["scores"][name] = summary = {
                "discordant_accuracy": ratio(view["pair_correct"], informative),
                "r02_discordant_accuracy": ratio(base_pair_correct, informative),
                "discordant_accuracy_minus_r02": ratio(view["pair_correct"] - base_pair_correct, informative),
                "challenger_positive_when_fixable": ratio(view["forced_top"] * fixable, fixable),
                "strongest_r02_challenger_positive_when_fixable": ratio(y[other[by_r02]] * fixable, fixable),
                "forced_accuracy_minus_strongest_r02_challenger": ratio(
                    (view["forced_top"] - y[other[by_r02]]) * fixable, fixable),
                "uniform_challenger_expected_accuracy_when_fixable": ratio((pos_count / widths) * fixable, fixable),
                "decisions": {}, "forced_swaps_by_confidence": {},
            }
            for mode, decision in view["decisions"].items():
                mask, winner, delta = decision["mask"], decision["winner"], decision["delta"]
                change = y[winner].astype(int) - base_y
                summary["decisions"][mode] = {
                    "swaps": int((wave & mask).sum()), "fixed": int((change[wave] > 0).sum()),
                    "spoiled": int((change[wave] < 0).sum()), "neutral_swaps": int((wave & mask & (change == 0)).sum()),
                    "positive_top": int(y[winner[wave]].sum()), "ndcg": float((base_ndcg[wave] + delta[wave]).mean()),
                    "delta_ndcg_all": ratio(delta, ones), "delta_ndcg_selected_only": ratio(delta, mask),
                    "selected_fixable": int((mask & wave & fixable).sum()),
                }
            confidence = view["confidence"]
            median, upper = view["median"], view["threshold"]
            forced_gain = actual_gain[view["selected"]]
            forced_outcome = signed[view["selected"]]
            bands = (("at_or_below_fit_median", confidence <= median),
                     ("above_median_through_fit_q90", (confidence > median) & (confidence <= upper)),
                     ("strictly_above_fit_q90", confidence > upper))
            for band, active in bands:
                changed = active & wave
                gains = forced_gain * active
                summary["forced_swaps_by_confidence"][band] = {
                    "feeds": int(changed.sum()), "fixed": int(((forced_outcome > 0) & changed).sum()),
                    "spoiled": int(((forced_outcome < 0) & changed).sum()),
                    "delta_ndcg_all": ratio(gains, ones), "delta_ndcg_selected_only": ratio(gains, active),
                }
        for name in names:
            if name == primary:
                continue
            p, q = views[primary], views[name]
            pd, qd = p["decisions"]["high"], q["decisions"]["high"]
            # Same action budget thresholds learned independently on identical OOF feeds.
            # Second contrast holds the primary's selected feed IDs fixed for both forced swaps.
            same = pd["mask"]
            result["primary_vs_control"][name] = {
                "ndcg_high": ratio(pd["delta"] - qd["delta"], ones),
                "forced_ndcg_on_primary_selection_all_feeds": ratio(
                    same * (actual_gain[p["selected"]] - actual_gain[q["selected"]]), ones),
                "discordant_accuracy": ratio(p["pair_correct"] - q["pair_correct"], informative),
                "forced_accuracy_on_fixable": ratio((p["forced_top"] - q["forced_top"]) * fixable, fixable),
            }
    output.mkdir(exist_ok=True, parents=True)
    frame.with_columns(pl.Series(k, v) for k, v in pair_artifact.items()).write_parquet(output / "pair_scores.parquet")
    pl.DataFrame(feed_artifact).write_parquet(output / "decisions.parquet")
    report["pair_scores_sha256"] = digest(output / "pair_scores.parquet")
    report["decisions_sha256"] = digest(output / "decisions.parquet")
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pairs", type=Path, default=Path("/tmp/avito-short-din-20261119/eval/pairs.npz"))
    cli.add_argument("--predictions", required=True, type=Path)
    cli.add_argument("--score", required=True, action="append")
    cli.add_argument("--primary", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    evaluate(args.pairs, args.predictions, args.output, args.score, args.primary)
