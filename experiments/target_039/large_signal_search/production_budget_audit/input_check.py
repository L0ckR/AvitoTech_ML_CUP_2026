"""Independent raw spot checks and exact integer combinatorics for full-bank inputs."""

import math
import numpy as np
import polars as pl
from collections import Counter
from .stage import HERE, WORK, inventory, write


def main():
    files, _, _, _, _ = inventory()
    universe = np.load(WORK / "terms.npy")
    root = WORK / "val"
    terms = np.load(root / "terms.npy")
    values = np.load(root / "real512.npy")
    rng = np.random.default_rng(303553)
    strata = [
        np.flatnonzero((values[:, 0] > 0) & (values[:, 1] > 1) & (values[:, 2] > 0)),
        np.flatnonzero(values[:, 0] > 1.5),
        np.flatnonzero((values[:, 0] == 0) & (values[:, 2] > 0)),
        np.flatnonzero(np.all(values == [0, 1, 0], axis=1)),
    ]
    select = np.unique(np.concatenate([rng.choice(s, 36, replace=False) for s in strata]))
    items = terms[select]
    index = np.searchsorted(universe, items)
    ixmap = dict(zip(index.tolist(), range(len(items))))
    view = np.zeros(len(items), "i4")
    target = view.copy()
    sham = view.copy()
    pos_counts = Counter()
    pos_positive = Counter()
    observed = [[] for _ in items]
    history = [Counter() for _ in items]
    source_users = np.load(WORK / "excluded.npy")
    sample_shards = set(rng.choice(512, 16, replace=False).tolist())
    sample_edges = 0
    sample_users = 0
    eligible_donor_violations = 0
    label_changes = 0
    for j, path in enumerate(files):
        with np.load(WORK / "strict-parts" / f"{j:03d}.npz") as src:
            ids = src["i"]
            positions = src["pos"]
            y = src["y"]
            s = src["s"]
            label_changes += int(np.count_nonzero(s != y))
            found = np.isin(ids, index)
            a = ids[found]
            p = positions[found]
            b = y[found]
            c = s[found]
            for item, pos, yy, ss in zip(a, p, b, c):
                row = ixmap[int(item)]
                view[row] += 1
                target[row] += yy
                sham[row] += ss
                observed[row].append(pos)
            hist = src["hist"]
            hterm = (hist >> 32).astype("i4")
            owners = (hist[np.isin(hterm, index)] & 0xFFFFFFFF).astype("i4")
            hi = hterm[np.isin(hterm, index)]
            for item, uid in zip(hi, owners):
                history[ixmap[int(item)]][int(uid)] += 1
            eligible_donor_violations += int((owners <= 0).sum()) + int(np.isin(owners, source_users).sum())
            pos_counts.update(dict(enumerate(src["poscount"].tolist())))
            pos_positive.update(dict(enumerate(src["possum"].tolist())))
            if j in sample_shards:
                truth = (
                    pl.scan_parquet(path)
                    .select("user_id", "item_id", "target", "pos", "history__item_id")
                    .filter(
                        (pl.col("user_id") > 0) & ~pl.col("user_id").is_in(pl.Series(source_users).implode())
                    )
                    .collect()
                )
                shown = (
                    truth.select("item_id", "target", "pos")
                    .explode("item_id", "target", "pos")
                    .filter(pl.col("item_id").is_in(pl.Series(items).implode()))
                )
                hh = (
                    truth.select("user_id", pl.col("history__item_id").alias("item_id"))
                    .explode("item_id")
                    .filter(pl.col("item_id").is_in(pl.Series(items).implode()))
                    .unique()
                )
                expected = sorted(zip(universe[a], b, p))
                assert expected == sorted(shown.select("item_id", "target", "pos").iter_rows())
                assert sorted(zip(universe[hi], owners)) == sorted(
                    hh.select("item_id", "user_id").iter_rows()
                )
                sample_edges += len(shown)
                sample_users += len(hh)
    assert eligible_donor_violations == 0
    scaled = [sum(1 - math.comb(512 - m, 8) / math.comb(512, 8) for m in h.values()) for h in history]
    ef = np.array(
        [sum((pos_positive[int(p)] + 0.4) / (pos_counts[int(p)] + 20) for p in obs) for obs in observed]
    )
    max_abs = {}
    for tag, count in [("real512", target), ("sham512", sham)]:
        xx = np.column_stack([np.log1p(view / 64), (1 + count / 64) / (1 + ef / 64), np.log1p(scaled)])
        actual = np.load(root / (tag + ".npy"))[select]
        errors = np.max(np.abs(xx - actual), axis=0)
        assert max(errors) < 1.0e-6
        max_abs[tag] = errors.tolist()
    write(
        HERE / "input-check.json",
        dict(
            distinct_items=len(select),
            source_shards=512,
            independently_original_shards=len(sample_shards),
            original_candidate_rows_confirmed=sample_edges,
            original_historical_user_item_pairs_confirmed=sample_users,
            retained_selected_occurrences=int(view.sum()),
            retained_selected_positives=int(target.sum()),
            historical_user_shard_incidences=sum(sum(h.values()) for h in history),
            violations_anonymous_or_official_source_uids=eligible_donor_violations,
            joint_source_target_label_changes=label_changes,
            max_abs_input_error=max_abs,
        ),
    )


if __name__ == "__main__":
    main()
