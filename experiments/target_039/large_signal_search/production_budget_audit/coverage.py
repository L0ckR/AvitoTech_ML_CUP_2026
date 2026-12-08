"""Quantify how many real labels receive new input support and the within-support ceiling."""

import json
import numpy as np
import polars as pl

from .stage import HERE, WORK, write
from ..sequential_transducer.context_readout.fit import make_baseline
from ..choice_expert.evaluate import components, FIT_END, TUNE_END
from ..exact_covisits.recent.release import depths


def ceilings(f, i, y, base, mask):
    a, n = components(f)
    r = depths(base, f, i, y)
    discount = 1 / np.log2(np.arange(n.max()) + 2)
    idcg = np.r_[1.0, discount.cumsum()][np.add.reduceat(y, a).astype("i4")]
    ys = y * mask
    contribution = np.add.reduceat(ys * discount[r - 1], a)
    best = np.zeros(len(n))
    second = np.zeros(len(n))
    fixed = 0
    for j, (offset, size) in enumerate(zip(a, n)):
        rr = slice(offset, offset + size)
        m = mask[rr]
        k = int(ys[rr].sum())
        slots = np.sort(r[rr][m])
        best[j] = discount[slots[:k] - 1].sum()
        order = np.lexsort((i[rr], y[rr], -base[rr], -ys[rr].astype("i4")))
        second[j] = discount[:size] @ y[rr][order] - discount[r[rr] - 1] @ y[rr]
        fixed += k > 0 and y[rr][r[rr] == 1].item() == 0
    return dict(
        permute_only_new_slots=float(((best - contribution) / idcg).mean()),
        promote_known_new_positives=float((second / idcg).mean()),
        top1_fixable_with_new_positive=int(fixed),
    )


def main():
    d, base, fit, meta = make_baseline()
    output = {}
    replay = {}
    components = ["item_log_views", "item_engagement", "item_log_history_users"]
    for mode in ("val", "test"):
        root = WORK / mode
        terms = np.load(root / "terms.npy")
        file = pl.read_parquet(root / "keys.parquet")
        row = np.searchsorted(terms, file["item_id"].to_numpy())
        np.testing.assert_array_equal(terms[row], file["item_id"])
        arms = {
            k: np.load(root / (k + ".npy"), mmap_mode="r")
            for k in ["old8", "replay8", "real8", "real64", "real512", "sham512"]
        }
        np.testing.assert_array_equal(arms["old8"], arms["replay8"])
        np.testing.assert_array_equal(arms["real512"][:, [0, 2]], arms["sham512"][:, [0, 2]])
        replay[mode] = dict(
            unique_ids=len(terms),
            rows=len(row),
            raw8_max_error=0,
            raw8_unequal=0,
            sham_exposure_or_history_unequal=0,
        )
        if mode == "val":
            np.testing.assert_array_equal(d["f"], file["feed_id"])
            np.testing.assert_array_equal(d["i"], file["item_id"])
            t = d["t"]
            masks = {
                "fit": fit,
                "cal": d["prior"],
                "early": (t > FIT_END) & (t <= TUNE_END),
                "late": t > TUNE_END,
            }
        else:
            masks = {"test": np.ones(len(row), bool)}
        for wave, m in masks.items():
            stats = {}
            rr = row[m]
            positive = d["y"][m].astype("i1") if mode == "val" else None
            for arm in ["old8", "real8", "real64", "real512"]:
                v = arms[arm][rr]
                stats[arm] = {}
                for name, known in [
                    ("views", v[:, 0] > 0),
                    ("history", v[:, 2] > 0),
                    ("either", (v[:, 0] > 0) | (v[:, 2] > 0)),
                ]:
                    entry = dict(rows=len(rr), covered=int(known.sum()), coverage=float(known.mean()))
                    if positive is not None:
                        entry.update(
                            positives=int(positive.sum()),
                            covered_positive=int(positive[known].sum()),
                            positive_coverage=float(positive[known].sum() / positive.sum()),
                        )
                    stats[arm][name] = entry
                stats[arm]["feature_means"] = dict(zip(components, v.mean(0, dtype="f8").tolist()))
                stats[arm]["feature_std"] = dict(zip(components, v.std(0, dtype="f8").tolist()))
            for arm in ["real64", "real512"]:
                old = arms["real8"][rr]
                new = arms[arm][rr]
                for cname, rule in [
                    ("new_view", (new[:, 0] > 0) & (old[:, 0] == 0)),
                    ("new_hist", (new[:, 2] > 0) & (old[:, 2] == 0)),
                    ("new_either", (new[:, [0, 2]].max(1) > 0) & (old[:, [0, 2]].max(1) == 0)),
                ]:
                    oracle = dict(rows=int(rule.sum()))
                    if positive is not None:
                        oracle.update(positives=int(positive[rule].sum()))
                        if wave in ["early", "late"]:
                            oracle.update(ceilings(d["f"][m], d["i"][m], positive, base[m], rule))
                    stats[arm][cname] = oracle
            output[wave] = stats
    scope = {}
    totals = json.loads((HERE / "budget.json").read_text())["full"]
    tables = ["real8", "real64", "real512"]
    U = np.load(WORK / "terms.npy")
    for name in tables:
        z = np.load(WORK / (name + "-counts.npz"))
        scope[name] = dict(
            distinct_union_query_ids_with_candidate_exposure=int((z["views"] > 0).sum()),
            actual_past_candidate_exposures=int(z["views"].sum()),
            actual_past_positive_labels=int(z["targets"].sum()),
            unique_union_ids_with_recorded_history=int((z["history8_equivalent"] > 0).sum()),
        )
    write(
        HERE / "coverage.json",
        dict(
            all_official_union_unique_ids=len(U),
            source_strict_no_anonymous=True,
            source_eligible_feeds=totals["source_eligible_feeds"],
            source_eligible_candidates=totals["source_eligible_candidates"],
            replay=replay,
            source_query_overlap=scope,
            waves=output,
        ),
    )
    print(
        "COVERAGE",
        [
            (w, {k: (v["views"]["covered"], v["history"]["covered"]) for k, v in row.items()})
            for w, row in output.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    main()
