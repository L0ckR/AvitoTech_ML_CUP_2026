"""Compare the two immutable, issued-recipe scores by length on existing validation slates."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from .. import collect, evaluate as study, forecast
from ... import evaluate as ev, seed_pool


HERE = Path(__file__).resolve().parent
SEGMENTS = ("1-50", "51-119", "120+")
POSITION_BANDS = {"1": (1, 1), "2-5": (2, 5), "6-10": (6, 10),
                  "11-30": (11, 30), "31+": (31, np.inf)}


def length_group(sizes):
    return np.searchsorted([50, 119], sizes)


def validation_scores(packed):
    results_path = collect.HERE / "results-200.json"
    endpoint = json.loads((collect.HERE / "endpoint-200.json").read_text())
    results = json.loads(results_path.read_text())
    if (endpoint["reference_sha"] != study.ISSUED_SHA or endpoint["member"] != "pool"
            or endpoint["weight"] != .5 or endpoint["comparison_sha"] != ev.sha(results_path)):
        raise ValueError("Expected the fixed 200 endpoint and CPU42/128 comparator")
    raw_path = forecast.forecast_path("val", 200)
    if ev.sha(raw_path) != results["input_sha"]:
        raise ValueError("The raw endpoint forecasts have changed")
    keys, offsets = seed_pool.canonical("val")
    raw = pl.read_parquet(raw_path, columns=[*ev.KEY, "last42", "last666"])
    if not raw.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Endpoint scores differ from the official candidate keys")
    parent = ev.parent_validation(packed, json.loads((ev.kernel.HERE / "submission.json").read_text()))
    issued, _ = study.issued_validation(keys, parent, offsets)
    columns = {name:raw[name].to_numpy() for name in ("last42", "last666")}
    logits = study.raw_model(columns, "last", "pool", offsets)
    candidate = ev.mixture(parent, logits, ev.standardized(parent, offsets),
                           ev.standardized(logits, offsets), endpoint["weight"])
    return candidate, issued, results


def compute_by_feed(packed, candidate, issued):
    f, i, y, off = (packed[k] for k in ("f", "i", "y", "off"))
    judge = ev.official_scorer()
    left, right = (ev.assess(raw, f, i, y, judge) for raw in (candidate, issued))
    out = dict(candidate=left["ndcg"], issued=right["ndcg"], delta=left["ndcg"] - right["ndcg"],
               top_helped=y[left["top"]] > y[right["top"]], top_hurt=y[left["top"]] < y[right["top"]],
               top_changed=left["top"] != right["top"])
    discount = np.r_[0., 1. / np.log2(np.arange(np.diff(off).max()) + 2.)]
    ideal = np.cumsum(discount)[np.add.reduceat(y.astype("i4"), off[:-1])]
    divisor = np.where(ideal > 0, ideal, 1.)
    for band, (lo, hi) in POSITION_BANDS.items():
        def contribution(rank):
            keep = (rank >= lo) & (rank <= hi)
            return np.add.reduceat(y * keep * discount[rank], off[:-1]) / divisor
        out[band] = contribution(left["rank"]) - contribution(right["rank"])
    np.testing.assert_allclose(sum(out[b] for b in POSITION_BANDS), out["delta"], atol=2e-15, rtol=0)
    return out


def summary(scores, mask):
    take = lambda name: scores[name][mask]
    return dict(feeds=int(mask.sum()), issued_ndcg=float(take("issued").mean()),
                candidate_ndcg=float(take("candidate").mean()), delta=float(take("delta").mean()),
                top1_helped=int(take("top_helped").sum()), top1_hurt=int(take("top_hurt").sum()),
                top1_changed=int(take("top_changed").sum()),
                ndcg_position_contributions={k:float(take(k).mean()) for k in POSITION_BANDS})


def analyze(scores, mask, lengths, test_fracs):
    total = summary(scores, mask)
    cells = {name:summary(scores, mask & (lengths == k)) for k, name in enumerate(SEGMENTS)
             if np.any(mask & (lengths == k))}
    if len(cells) != len(SEGMENTS):
        raise ValueError("Cannot standardize a time window with missing length cells")
    std = {metric:sum(test_fracs[k] * cells[name][metric] for k, name in enumerate(SEGMENTS))
           for metric in ("issued_ndcg", "candidate_ndcg", "delta")}
    np.testing.assert_allclose(std["candidate_ndcg"]-std["issued_ndcg"], std["delta"], rtol=0, atol=2e-12)
    for metric in ("feeds", "top1_helped", "top1_hurt", "top1_changed"):
        assert sum(c[metric] for c in cells.values()) == total[metric]
    return dict(observed=total, by_length=cells, at_test_length_mix=std)


def main():
    with np.load(ev.DATA) as cache:
        data = dict(cache)
    candidate, issued, baseline = validation_scores(data)
    scores = compute_by_feed(data, candidate, issued)
    parent_receipt = json.loads((ev.kernel.HERE / "submission.json").read_text())
    if ev.sha(ev.TEMPLATE) != parent_receipt["template_sha256"]:
        raise ValueError("Test template has changed")
    _, test_off = seed_pool.canonical("test")
    test_counts = np.bincount(length_group(np.diff(test_off)), minlength=3)
    test_fracs = test_counts / test_counts.sum()
    off = data["off"]
    groups = {k:data[k] for k in ev.GROUPS}
    external = groups["early"] | groups["late"]
    available = groups["cal"] | external
    lengths = length_group(np.diff(off))
    all_groups = dict(groups, external=external, calibration_and_external=available)
    result = {k:analyze(scores, mask, lengths, test_fracs) for k, mask in all_groups.items()}
    for k in groups:
        for field, orig in (("candidate_ndcg", "lastpool"), ("issued_ndcg", "issued")):
            np.testing.assert_allclose(result[k]["observed"][field], baseline["waves"][k]["scores"][orig],
                                       rtol=0, atol=1e-12)
    times = data["t"][off[:-1]]
    bucket = times.astype("i8") // (6 * 3600) * (6 * 3600)
    fixed_hours = {}
    for t in np.unique(bucket[available]):
        mask = available & (bucket == t)
        fixed_hours[datetime.fromtimestamp(int(t), tz=timezone.utc).isoformat()] = dict(
            waves={k:int((m & mask).sum()) for k, m in groups.items() if (m & mask).any()},
            **analyze(scores, mask, lengths, test_fracs))
    n_fit = int(data["fit"].sum())
    n_purged = int((~(available | data["fit"])).sum())
    assert (available.sum(), external.sum(), n_fit, n_purged) == (9404, 6880, 5006, 13)
    note = dict(endpoint="lastpool200, equal standardized seeds; fixed parent mixture weight 0.5",
                reference="issued CPU42/128 at the same parent weight 0.5",
                reference_submission_sha=study.ISSUED_SHA, raw_prediction_sha=baseline["input_sha"],
                val_archive_sha=ev.DATA_SHA, test_template_sha=parent_receipt["template_sha256"],
                test_feeds_by_length=dict(zip(SEGMENTS, map(int, test_counts))),
                test_fraction_by_length=dict(zip(SEGMENTS, test_fracs)),
                support=dict(available_including_cal=9404, external=6880, parent_fit_excluded=n_fit,
                             known_buyer_overlap_excluded=n_purged),
                method="Official pessimistic ties. One vote per feed. Standardization uses only official test lengths. "
                       "Assumes transfer of within-length wave contrasts; no absolute Public estimate. "
                       "Cal is a previously tuned OOF proxy. Equal six-hour UTC blocks fixed on the clock.",
                waves=result, fixed_six_hour_utc=fixed_hours)
    ev.write_report(HERE/"results.json", note)
    for k, v in result.items():
        r = v["observed"]
        print(k, r["feeds"], r["top1_helped"], r["top1_hurt"], r["delta"], v["at_test_length_mix"]["delta"],
              {name:(c["feeds"], c["top1_helped"], c["top1_hurt"], round(c["delta"], 7))
               for name,c in v["by_length"].items()}, flush=True)


if __name__ == "__main__":
    main()
