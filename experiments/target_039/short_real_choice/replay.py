"""Replay a frozen real-choice policy from its keyed predictions and original r02 ranks."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from evaluate import ranking_metrics


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(actual, expected, description):
    if actual != expected:
        raise ValueError(f"{description}: {actual!r} != {expected!r}")


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def choice_pool(d):
    groups = [[] for _ in d["ids"]]
    for g, a, b in zip(d["owner"], d["first"], d["other"]):
        if d["feed"][b] != d["ids"][g] or d["feed"][a] != d["ids"][g]:
            raise ValueError("Pair crosses feed boundaries")
        groups[g].append((a, b))
    return groups


def replay(fixture, output, reference, raw):
    report = json.loads((output / "results.json").read_text())
    frozen = json.loads((fixture / "prepared.json").read_text())
    check(digest(fixture / "pairs.npz"), frozen["pairs_sha256"], "frozen pair hash")
    check(report["pairs_sha256"], frozen["pairs_sha256"], "reported frozen pair hash")
    for name, key in (("pair_scores", "pair_scores_sha256"), ("decisions", "decisions_sha256")):
        check(digest(output / f"{name}.parquet"), report[key], name)
    with np.load(fixture / "pairs.npz", allow_pickle=False) as snapshot:
        d = dict(snapshot)
    ids, items, f, y, ranks = (d[k] for k in ("ids", "item", "feed", "y", "base"))
    wave, widths = d["wave"], d["widths"]
    decisions = pl.read_parquet(output / "decisions.parquet").sort("feed_id")
    np.testing.assert_array_equal(ids, decisions["feed_id"])
    np.testing.assert_array_equal(wave, decisions["wave"])
    np.testing.assert_array_equal(np.bincount(wave), [3116, 844, 2015])
    if widths.min() < 5 or widths.max() > 50:
        raise ValueError("A feed is outside the short segment")
    meta = (pl.scan_parquet(sorted(raw.glob("*.parquet"))).select("feed_id", "timestamp")
            .filter(pl.col("feed_id").is_in(pl.Series(ids).implode())).sort("feed_id").collect())
    np.testing.assert_array_equal(ids, meta["feed_id"])
    timestamp = meta["timestamp"].to_numpy()
    expected_wave = (timestamp > 1790110848).astype(int) + (timestamp > 1790233728).astype(int)
    np.testing.assert_array_equal(wave, expected_wave)
    held_rows = np.repeat(wave > 0, widths)
    official = (pl.scan_parquet(reference).select("feed_id", "item_id", "target", "score")
                .filter(pl.col("feed_id").is_in(pl.Series(ids[wave > 0]).implode()))
                .sort("feed_id", "item_id").collect())
    for col, v in (("feed_id", f), ("item_id", items), ("target", y), ("score", ranks)):
        np.testing.assert_array_equal(v[held_rows], official[col])
    pairs = pl.read_parquet(output / "pair_scores.parquet")
    keys = list(pairs.select("feed_id", "leader_id", "challenger_id").iter_rows())
    loc = {k: row for row, k in enumerate(keys)}
    groups = choice_pool(d)
    fixed = {(int(fid), int(items[a]), int(items[b])) for fid, pairs_g in zip(ids, groups) for a, b in pairs_g}
    check(len(set(keys)), len(keys), "unique pair key count")
    if fixed != set(keys):
        raise ValueError("Pair-scores parquet changed the set of proposed exchanges")
    expected_top = d["starts"] + np.array([np.argmax(ranks[k:k+n]) for k, n in zip(d["starts"], widths)])
    check(bool(np.all(ranks[expected_top] == widths)), True, "ordinal top rank")
    np.testing.assert_array_equal(items[expected_top], decisions["incumbent_id"])
    np.testing.assert_array_equal(y[expected_top], decisions["incumbent_target"])
    within = [np.asarray([b for _, b in group]) for group in groups]
    positive_rivals = np.asarray([y[c].sum() for c in within])
    r02_rival = np.asarray([c[np.argmax(ranks[c])] for c in within])
    fixable = (y[expected_top] == 0) & (positive_rivals > 0)
    ord_source = np.fromiter((loc[(int(f[a]), int(items[a]), int(items[b]))]
                              for a, b in zip(d["first"], d["other"])), dtype=int)
    outcome = y[d["other"]].astype(int) - y[d["first"]].astype(int)
    unequal = outcome != 0
    columns = list(report["fit_thresholds"])
    audit = {"pairs": len(keys), "eligible_feeds": len(ids), "all_candidate_rows": len(f),
             "scores_hash": digest(output / "pair_scores.parquet"), "signals": {}}
    for name in columns:
        raw_score = pairs[name].to_numpy()
        if not np.isfinite(raw_score).all():
            raise ValueError(f"Nonfinite values in {name}")
        winner, signed_winner, confidence = [], [], []
        for g, group in enumerate(groups):
            vals, delta = {}, {}
            for a, b in group:
                check(a, expected_top[g], "candidate compared with official incumbent")
                s = raw_score[loc[(int(ids[g]), int(items[a]), int(items[b]))]]
                position = int(widths[g] - ranks[b] + 1)
                vals[b] = s
                delta[b] = s * (1 - 1/np.log2(1+position))
            raw_best = min(vals, key=lambda b: (-vals[b], items[b]))
            best = min(delta, key=lambda b: (-delta[b], items[b]))
            signed_winner.append(raw_best)
            winner.append(best)
            confidence.append(delta[best])
        winner, signed_winner, confidence = map(np.asarray, (winner, signed_winner, confidence))
        np.testing.assert_array_equal(items[signed_winner], decisions[f"{name}_candidate_signed_best_id"])
        np.testing.assert_array_equal(items[winner], decisions[f"{name}_candidate_id"])
        close(confidence, decisions[f"{name}_confidence"])
        threshold = float(np.quantile(confidence[wave == 0], .9))
        close(threshold, report["fit_thresholds"][name]["quantile"])
        audit["signals"][name] = tracked = {"fit_q90": threshold, "slices": {}}
        for number, split in ((1, "early"), (2, "late")):
            selected_feeds = wave == number
            rows = np.repeat(selected_feeds, widths)
            reference_metric = ranking_metrics(f[rows], y[rows], ranks[rows])["ndcg"]
            stats = report["waves"][split]
            check(int(selected_feeds.sum()), stats["feeds"], "number of feeds")
            close(reference_metric, stats["r02_ndcg"])
            summary = stats["scores"][name]
            affected = selected_feeds & fixable
            informative_pairs = selected_feeds[d["owner"]] & unequal
            delta_sign = np.sign(raw_score[ord_source][informative_pairs]) * outcome[informative_pairs]
            check(int(affected.sum()), stats["fixable_feeds"], "fixable feeds")
            check(int(informative_pairs.sum()), stats["discordant_pairs"], "discordant pairs")
            close(((delta_sign + 1) / 2).mean(), summary["discordant_accuracy"]["value"])
            close(np.mean(outcome[informative_pairs] < 0), summary["r02_discordant_accuracy"]["value"])
            close(y[signed_winner[affected]].mean(), summary["challenger_positive_when_fixable"]["value"])
            close(y[r02_rival[affected]].mean(), summary["strongest_r02_challenger_positive_when_fixable"]["value"])
            tracked["slices"][split] = {}
            modes = summary["decisions"]
            for mode, published in modes.items():
                if mode == "high":
                    cutoff = max(0, threshold)
                elif mode == "all_positive":
                    cutoff = 0.
                elif mode == "fit_top_decile":
                    cutoff = threshold
                else:
                    raise ValueError(f"Unknown decision rule {mode}")
                swap = confidence > cutoff
                chosen = np.where(swap, winner, expected_top)
                np.testing.assert_array_equal(items[chosen], decisions[f"{name}_{mode}_winner_id"])
                np.testing.assert_array_equal(swap, decisions[f"{name}_{mode}_swap"])
                selected = expected_top[selected_feeds]
                promoted = chosen[selected_feeds]
                rank = ranks.copy()
                rank[selected], rank[promoted] = ranks[promoted], ranks[selected]
                # Direct full-list competition scorer independent of incremental-gain formula.
                metric = ranking_metrics(f[rows], y[rows], rank[rows])["ndcg"]
                changed_label = y[promoted].astype(int) - y[selected].astype(int)
                checks = {"swaps": int(np.count_nonzero(selected != promoted)),
                          "fixed": int(np.count_nonzero(changed_label == 1)), "spoiled": int(np.count_nonzero(changed_label == -1)),
                          "positive_top": int(y[promoted].sum())}
                for key, val in checks.items():
                    check(val, published[key], f"{split} {name} {mode} {key}")
                close(metric, published["ndcg"])
                close(metric-reference_metric, published["delta_ndcg_all"]["value"])
                close(metric-reference_metric, decisions[f"{name}_{mode}_delta"].to_numpy()[selected_feeds].mean())
                tracked["slices"][split][mode] = {**checks, "r02_ndcg": reference_metric, "ndcg": metric,
                                                  "all_feed_delta": metric-reference_metric}
            median = float(np.median(confidence[wave == 0]))
            bounds = {"at_or_below_fit_median": confidence <= median,
                      "above_median_through_fit_q90": (confidence > median) & (confidence <= threshold),
                      "strictly_above_fit_q90": confidence > threshold}
            for band, mask in bounds.items():
                eligible = selected_feeds & mask
                published = summary["forced_swaps_by_confidence"][band]
                check(int(eligible.sum()), published["feeds"], "confidence bin count")
                original, chosen = expected_top[eligible], winner[eligible]
                z = y[chosen].astype(int) - y[original].astype(int)
                check(int((z > 0).sum()), published["fixed"], "confidence bin fixes")
                check(int((z < 0).sum()), published["spoiled"], "confidence bin spoils")
                swapped = ranks.copy()
                swapped[chosen], swapped[original] = ranks[original], ranks[chosen]
                metric = ranking_metrics(f[rows], y[rows], swapped[rows])["ndcg"]
                close(metric-reference_metric, published["delta_ndcg_all"]["value"])
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path("/tmp/avito-short-din-20261119/eval"))
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("/tmp/avito-fulltrain/results/train-r02/ensemble-validation.parquet"))
    parser.add_argument("--raw", type=Path, default=Path("/tmp/avito-model-plan/real_val/impressions"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = replay(args.fixture, args.results, args.reference, args.raw)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(f"Replayed all {receipt['pairs']} pairs, {len(receipt['signals'])} scores and both held slices.")
