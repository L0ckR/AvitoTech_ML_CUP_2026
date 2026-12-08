"""Compare batched pairwise gradients with individual raw occurrences and a scalar reference."""

import numpy as np
import polars as pl
from scipy.special import expit
from .data import HERE, PAIRS, WORK, torch, write
from .run import ARMS, get_pairs, weighted_pair_loss
from ..witness_choice.stage import WORK as WITNESS
from ..exact_covisits.release.features import VAL, TEST


def main():
    grouped = pl.read_parquet(PAIRS).sort(
        "feed_id", "positive_sorted_slot", "negative_sorted_slot"
    )
    feeds = grouped["feed_id"].unique().sort().to_numpy()
    actual = (
        pl.read_parquet(WITNESS / "production/roster.parquet")
        .filter(pl.col("feed_id").is_in(pl.Series(feeds).implode()))
        .sort("feed_id")
    )
    val, test = [
        pl.scan_parquet(str(r / "*.parquet")).select("user_id", "timestamp").collect()
        for r in [VAL, TEST]
    ]
    src_users = actual["user_id"].to_numpy()
    audit = {
        "official_users_in_source": int(len(np.intersect1d(src_users, val["user_id"]))),
        "test_users_in_source": int(len(np.intersect1d(src_users, test["user_id"]))),
        "source_time": [actual["timestamp"].min(), actual["timestamp"].max()],
        "official_time": [val["timestamp"].min(), val["timestamp"].max()],
    }
    assert (
        audit["official_users_in_source"] == 0
        and actual["timestamp"].max() < val["timestamp"].min()
    )
    rng = np.random.default_rng(220311)
    chosen = np.sort(rng.choice(feeds, 256, replace=False))
    slates = (
        pl.scan_parquet(str(WORK / "stage/raw-*.parquet"))
        .filter(pl.col("feed_id").is_in(pl.Series(chosen).implode()))
        .select("feed_id", "item_id", "pos", "target")
        .collect()
        .sort("feed_id")
    )
    np.testing.assert_array_equal(slates["feed_id"], chosen)
    subset = grouped.filter(pl.col("feed_id").is_in(pl.Series(chosen).implode()))
    counts = subset.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()
    offsets = np.r_[0, counts.cumsum()].astype("i8")
    ratios = {
        k: ("true_weight" if k == "true" else "shuffled_weight")
        for k in ["true", "shuffled"]
    }
    norms = {
        k: float(
            (grouped["pair_mass"].cast(pl.Float64) * grouped[v]).sum() / len(feeds)
        )
        for k, v in ratios.items()
    }
    norms["ordinary"] = grouped["pair_mass"].cast(pl.Float64).sum() / len(feeds)
    weights = {
        k: (
            subset["pair_mass"].to_numpy()
            * (1.0 if k == "ordinary" else subset[ratios[k]].to_numpy())
            / norms[k]
        )
        for k in ARMS
    }
    width = slates["item_id"].list.len().max()
    slots = {}
    labels = {}
    for j, (_, items, positions, targets) in enumerate(slates.iter_rows()):
        for h, (i, p, y) in enumerate(zip(items, positions, targets)):
            key = (chosen[j], i, p)
            assert key not in slots
            slots[key] = (j, h)
            labels[key] = y
    pairlist = list(subset.iter_rows(named=True))
    pos = []
    neg = []
    for r in pairlist:
        pk = (r["feed_id"], r["positive_id"], r["positive_pos"])
        nk = (r["feed_id"], r["negative_id"], r["negative_pos"])
        assert labels[pk] == 1 and labels[nk] == 0 and slots[pk][0] == slots[nk][0]
        pos.append(slots[pk][1])
        neg.append(slots[nk][1])
    z = dict(
        offsets=offsets,
        positive=np.asarray(pos),
        negative=np.asarray(neg),
        weight=weights,
    )
    all_scores = rng.normal(size=(len(chosen), width)).astype("f4")
    shuffled_ids = rng.permutation(len(chosen))
    results = {}
    for arm in ARMS:
        x = torch.from_numpy(all_scores[shuffled_ids]).requires_grad_(True)
        loss = weighted_pair_loss(
            x, get_pairs(z, shuffled_ids, arm, "cpu"), len(shuffled_ids)
        )
        loss.backward()
        g = np.zeros_like(all_scores, dtype="f8")
        value = 0
        for j, row in enumerate(pairlist):
            k, pos_slot = slots[
                (row["feed_id"], row["positive_id"], row["positive_pos"])
            ]
            _, neg_slot = slots[
                (row["feed_id"], row["negative_id"], row["negative_pos"])
            ]
            margin = float(all_scores[k, pos_slot]) - float(all_scores[k, neg_slot])
            scale = (
                row["pair_mass"] * (1.0 if arm == "ordinary" else row[ratios[arm]])
            ) / (norms[arm] * len(chosen))
            value += scale * np.logaddexp(0.0, -margin)
            g[k, pos_slot] -= scale * expit(-margin)
            g[k, neg_slot] += scale * expit(-margin)
        maxerr = float(np.max(np.abs(g[shuffled_ids] - x.grad.numpy())))
        err = float(abs(loss.item() - value))
        assert maxerr < 1e-8 and err < 1e-6
        results[arm] = dict(loss_error=err, max_gradient_error=maxerr)
    write(
        HERE / "gradient-audit.json",
        dict(**audit, slates=len(chosen), pairs=len(subset), arm=results),
    )
    print(audit, results, flush=True)


if __name__ == "__main__":
    main()
