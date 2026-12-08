"""Evaluate complete official randomized val forecasts and pair them to archived SWA512."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate import ranking_metrics

KEYS = ["feed_id", "item_id"]
METRICS = ["ndcg", "ndcg_at_10", "ndcg_at_30"]
# Boundaries used in experiments/target_039/learner/fit.py.
FIT_END, TUNE_END = 1790110848, 1790233728
EXPECTED = {"all": (14423, 1389971), "fit_period": (7543, 727761),
            "early": (2069, 202266), "late": (4811, 459944)}
ARCHIVE = ROOT / ("experiments/target_039/large_signal_search/retrieved_history_ranker/"
                  "weight_average/segment_gap/per-feed.parquet")


def read_labels(raw):
    paths = sorted((raw / "val" / "impressions").glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No val/impressions/*.parquet under {raw}")
    raw_feeds = pl.read_parquet(paths, columns=["feed_id", "timestamp", "item_id", "target"])
    if raw_feeds["feed_id"].n_unique() != raw_feeds.height:
        raise ValueError("Raw validation contains repeated feed IDs")
    return raw_feeds.explode("item_id", "target")


def align(labels, forecast):
    """Align exact integer keys, independently of source order, and verify embedded targets."""
    cols = [*KEYS, "score"] + (["target"] if "target" in forecast.columns else [])
    forecast = forecast.select(cols)
    if labels.height == 0 or forecast.height != labels.height:
        raise ValueError(f"Prediction row count {forecast.height} differs from label count {labels.height}")
    for frame in (labels, forecast):
        if not all(frame.schema[k].is_integer() for k in KEYS) or frame.null_count().to_numpy().any():
            raise ValueError("Expected integer candidate keys and non-null inputs")
    if not forecast.schema["score"].is_numeric():
        raise ValueError("Expected numeric predictions")
    labels = labels.with_columns(pl.col(KEYS).cast(pl.Int64))
    forecast = forecast.with_columns(pl.col(KEYS).cast(pl.Int64), pl.col("score").cast(pl.Float32))
    if not forecast["score"].is_finite().all() or not labels["target"].is_in([0, 1]).all():
        raise ValueError("Expected finite float32 scores and binary official labels")
    joined = labels.join(forecast, on=KEYS, how="left", validate="1:1", suffix="_predicted")
    if joined["score"].null_count():
        raise ValueError("Candidate keys in predictions differ from official validation")
    if "target_predicted" in joined.columns and not (joined["target_predicted"] == joined["target"]).all():
        raise ValueError("Embedded prediction targets differ from official targets")
    return joined.sort(KEYS)


def per_feed(joined):
    feeds, labels, scores, times = (joined[k].to_numpy() for k in ("feed_id", "target", "score", "timestamp"))
    starts = np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1]
    records = []
    for lo, hi in zip(starts, np.r_[starts[1:], len(feeds)], strict=True):
        row = ranking_metrics(feeds[lo:hi], labels[lo:hi], scores[lo:hi])
        row.update(feed_id=int(feeds[lo]), timestamp=int(times[lo]))
        records.append(row)
    return pl.DataFrame(records)


def add_baseline(frame, path):
    base = pl.read_parquet(path, columns=["feed_id", "M", "K", "early", "late", "mean512", "issued_swa512"])
    if base.height != frame.height:
        raise ValueError("SWA512 feed count differs from raw validation")
    base = base.with_columns(pl.col("feed_id").cast(pl.Int64))
    paired = frame.join(base, on="feed_id", how="left", validate="1:1")
    ts = paired["timestamp"]
    early, late = (ts > FIT_END) & (ts <= TUNE_END), ts > TUNE_END
    if (paired["M"].null_count() or not (paired["M"] == paired["rows"]).all()
            or not (paired["K"] == paired["positives"]).all()
            or not paired["early"].equals(early) or not paired["late"].equals(late)):
        raise ValueError("SWA512 archive differs in keys, slate size, label count, or wave")
    for col, mask in [("mean512", paired["M"] > 0), ("issued_swa512", early | late)]:
        series = paired.filter(mask)[col]
        if series.null_count() or not series.is_finite().all() or not series.is_between(0, 1 + 1e-12).all():
            raise ValueError(f"Invalid per-feed values for {col}")
    return paired


def summary(rows):
    result = {k: float(rows[k].mean()) for k in METRICS}
    result.update(groups=rows.height, rows=int(rows["rows"].sum()), positives=int(rows["positives"].sum()))
    if "mean512" in rows.columns:
        paired = {}
        for model in ["mean512", "issued_swa512"]:
            # Issued SWA512 has per-feed measurements on the two held waves only.
            compared = rows.filter(pl.col(model).is_not_null())
            if compared.height:
                diff = compared["ndcg"] - compared[model]
                paired[model] = {"groups": compared.height, "candidate_ndcg": float(compared["ndcg"].mean()),
                                 "baseline_ndcg": float(compared[model].mean()), "delta_ndcg": float(diff.mean()),
                                 "improved": int((diff > 1e-12).sum()), "degraded": int((diff < -1e-12).sum())}
        result["paired"] = paired
    return result


def organizer_scorer(archive):
    with ZipFile(archive) as files:
        source = files.read("calculate_metrics.py")
    signature = hashlib.sha256(source).hexdigest()
    if signature != "f4d726d406abaff73ec90d3d7579d4132cea1c103465b4d85cc44973875a82ec":
        raise ValueError("Unexpected competition scorer")
    namespace = {"__name__":"organizer_calculator"}
    exec(compile(source,"calculate_metrics.py","exec"), namespace)
    return namespace["metrics"],signature


def evaluate(raw, scores, baseline, *, column="score", official_zip=None):
    predictions = pl.read_parquet(scores,columns=[*KEYS,column]).rename({column:"score"}) if column!="score" else pl.read_parquet(scores)
    joined = align(read_labels(raw), predictions)
    frame = per_feed(joined)
    if baseline is not None:
        frame = add_baseline(frame, baseline)
    ts = frame["timestamp"]
    groups = {"all": frame, "fit_period": frame.filter(ts <= FIT_END),
              "early": frame.filter((ts > FIT_END) & (ts <= TUNE_END)), "late": frame.filter(ts > TUNE_END)}
    if any((rows.height, rows["rows"].sum()) != EXPECTED[name] for name, rows in groups.items()):
        raise ValueError("Incomplete official val or incorrect temporal split")
    report = {"scores": str(scores), "baseline_archive": str(baseline) if baseline else None,
              "fit_end": FIT_END, "tune_end": TUNE_END, "waves": {name: summary(rows) for name, rows in groups.items()}}
    if official_zip:
        scorer,signature = organizer_scorer(official_zip)
        checks = {}
        for name,rows in groups.items():
            selected = joined.join(rows.select("feed_id"),on="feed_id",how="semi")
            control = scorer(selected.select("feed_id","target","score"))
            if any(abs(control[k]-report["waves"][name][k])>1e-10 for k in METRICS):
                raise ValueError(f"Independent official metrics differ for {name}")
            checks[name] = {k:float(control[k]) for k in METRICS}
        with scores.open("rb") as handle:
            score_sha = hashlib.file_digest(handle,"sha256").hexdigest()
        report["official_check"] = dict(scorer_sha256=signature,scores_sha256=score_sha,column=column,waves=checks)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Competition directory containing val/impressions")
    parser.add_argument("--scores", type=Path, required=True, help="Full-val candidate predictions Parquet")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON metrics")
    parser.add_argument("--column", default="score", help="Named score in a validation table with multiple models")
    parser.add_argument("--official-zip",type=Path,help="Check all three metrics with the competition calculator")
    parser.add_argument("--baseline", type=Path, default=ARCHIVE if ARCHIVE.is_file() else None,
                        help="Archived SWA512 segment_gap/per-feed.parquet")
    args = parser.parse_args()
    result = evaluate(args.raw, args.scores, args.baseline,column=args.column,official_zip=args.official_zip)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=args.out.parent, delete=False) as out:
        temp = Path(out.name)
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    temp.replace(args.out)
    print(json.dumps({k: v["ndcg"] for k,v in result["waves"].items()}))


if __name__ == "__main__":
    main()
