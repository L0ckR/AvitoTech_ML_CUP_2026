"""Check the raw next-state signal within a small r02-rank neighborhood."""

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import paired_bootstrap

FIELDS = ["true_next", "reverse_next", "node_logprior"]
KEYS = ["feed_id", "item_id"]
MAX_GAP = 5


def matched_choices(table, expected, meta, features):
    inputs = (pl.scan_parquet(features).select(*KEYS, *FIELDS, "available")
              .join(table.select(KEYS).lazy(), on=KEYS, how="semi").sort(KEYS).collect())
    if not inputs.select(*KEYS, "available").equals(table.select(*KEYS, "available")):
        raise ValueError("Missing raw signal or mismatched coverage in the real-choice audit")
    x = inputs.select(FIELDS).to_numpy().astype(float)
    active = table["available"].to_numpy()
    if not np.isfinite(x[active]).all():
        raise ValueError("Missing teacher score on a covered candidate")
    lift = x[:, :2] - x[:, 2:3]
    feed, item, rank = (table[k].to_numpy() for k in (*KEYS, "r02_rank"))
    target = expected["target"].to_numpy()
    groups, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    np.testing.assert_array_equal(groups, meta["feed_id"])
    # Sorting exact ranks once makes the two slots at each distance explicit.
    order = np.lexsort((rank, feed))
    outcomes = []
    for g, (start, size) in enumerate(zip(starts, sizes, strict=True)):
        block = order[start:start+size]
        for pos in np.flatnonzero(active[block] & (target[block] == 1)):
            positive = block[pos]
            for gap in range(1, MAX_GAP+1):
                nearby = [block[j] for j in (pos-gap, pos+gap) if 0 <= j < size]
                alternatives = [j for j in nearby if active[j] and target[j] == 0
                                and np.any(np.abs(lift[positive] - lift[j]) > 1e-7)]
                if alternatives:
                    chosen = min(alternatives, key=lambda j: item[j])
                    delta = lift[positive] - lift[chosen]
                    accuracy = np.where(np.abs(delta) <= 1e-7, .5, delta > 0)
                    outcomes.append((g, gap, *accuracy, rank[positive] < rank[chosen]))
                    break
    values = np.asarray(outcomes).reshape(-1,5)
    ix = values[:,0].astype(int)
    out = {}
    for name, early in (("early", True), ("late", False)):
        mask = meta["tuning"].to_numpy()[ix] == early
        if not mask.any():
            out[name] = {"pairs": 0}
            continue
        rows = values[mask]
        users = meta["user_cluster"].to_numpy()[ix[mask]]
        true, reverse, baseline = rows[:,2:].T
        confidence = {}
        for key, delta in (("signal_minus_reverse", true-reverse), ("signal_minus_half", true-.5),
                           ("signal_minus_r02", true-baseline)):
            result = paired_bootstrap(delta, users)
            confidence[key] = {"difference": result["delta_ndcg"], "ci95": result["ci95"]}
        out[name] = {
            "pairs": len(rows), "feeds_with_pairs": len(np.unique(ix[mask])), "user_clusters": len(np.unique(users)),
            "mean_distance": float(rows[:,1].mean()), "signal_accuracy": float(true.mean()),
            "reverse_accuracy": float(reverse.mean()), "r02_accuracy": float(baseline.mean()),
            "signal_ties": int(np.sum(true == .5)), "reverse_ties": int(np.sum(reverse == .5)),
            "differences": confidence,
        }
    return {"pairing": "Each covered positive vs the nearest covered negative within five r02 ranks in the same "
            "feed; at least one of the two raw log-lifts must differ by >1e-7. Equal distances favor the lower "
            "item_id. Scores are log(next-state probability) minus log(state prior). Ties within 1e-7 count "
            "as half a correct choice. Negative candidates can repeat across positive anchors. Cluster intervals "
            "use the same 5,000 draws by user as the NDCG evaluation, with each pair weighted equally.",
            "waves": out}
