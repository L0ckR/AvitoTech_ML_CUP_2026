"""Train fresh CatBoost splits across eight disjoint user-feed blocks covering all 512 shards."""

import json, time
import numpy as np
from catboost import Pool, CatBoostRanker, sum_models

from .stage import HERE, WORK, WIDTH
from .train import TREES


def groups():
    rng = np.random.default_rng(891123)
    stages = []
    total = np.zeros(1200, "i8")
    pos = np.zeros(1200, "f8")
    for name in ("old", "added"):
        p = WORK / name
        off = np.load(p / "offsets.npy")
        n = len(off) - 1
        fold = np.zeros(n, "u1")
        fold[rng.permutation(n)] = (np.arange(n) % 8).astype("u1")
        x = np.load(p / "x.npy", mmap_mode="r")
        c = np.load(p / "pos-cell.npy", mmap_mode="r")
        y = np.load(p / "y.npy", mmap_mode="r")
        total += np.bincount(c, minlength=len(total))
        pos += np.bincount(c, weights=y, minlength=len(total))
        stages.append((fold, off, x, c, y))
    p = (pos + 80 * pos.sum() / total.sum()) / (total + 80)
    return stages, (np.log(p) - np.log1p(-p)).astype("f4")


def build(states, cell_logit, k):
    groups = []
    counts = []
    slices = []
    for fold, off, x, c, y in states:
        members = fold == k
        sz = np.diff(off)
        rows = np.flatnonzero(np.repeat(members, sz))
        slices.append((x, c, y, rows))
        groups.append(sz[members])
        counts.append(len(rows))
    group = np.concatenate(groups)
    rows = sum(counts)
    features = np.empty((rows, WIDTH), "f4", order="F")
    target = np.empty(rows, "u1")
    initial = np.empty(rows, "f4")
    used = 0
    for x, c, y, indices in slices:
        for lo in range(0, len(indices), 70000):
            ix = indices[lo : lo + 70000]
            sl = slice(used, used + len(ix))
            features[sl] = x[ix]
            target[sl] = y[ix]
            initial[sl] = cell_logit[c[ix]]
            used += len(ix)
    assert used == len(target)
    assert np.all(
        np.add.reduceat(target.astype("i4"), np.r_[0, np.cumsum(group[:-1])]) == 1
    )
    return Pool(
        features,
        target,
        group_id=np.repeat(np.arange(len(group), dtype="i4"), group),
        baseline=initial,
        thread_count=4,
    ), dict(feeds=len(group), rows=rows)


def main():
    states, offset = groups()
    dest = WORK / "stream512"
    dest.mkdir(exist_ok=True)
    previous = None
    bags = []
    for k in range(8):
        tic = time.perf_counter()
        pool, count = build(states, offset, k)
        settings = dict(
            iterations=TREES // 8,
            depth=6,
            learning_rate=0.15,
            loss_function="QuerySoftMax",
            l2_leaf_reg=12.0,
            border_count=32,
            random_seed=666 + k,
            task_type="CPU",
            thread_count=4,
            bootstrap_type="Bernoulli",
            subsample=0.6,
            sampling_unit="Group",
            random_strength=0.6,
            rsm=0.85,
            train_dir=str(dest / f"fit-{k}"),
            metric_period=15,
            verbose=False,
        )
        model = CatBoostRanker(**settings)
        if previous is not None:
            original = pool.get_baseline().ravel().copy()
            pool.set_baseline(np.zeros(len(original), "f4"))
            prior = np.asarray(previous.predict(pool, thread_count=4), dtype="f4")
            pool.set_baseline(original + prior)
        model.fit(pool)
        if previous is not None:
            model = sum_models([previous, model], [1.0, 1.0])
        del pool
        assert model.tree_count_ == (k + 1) * TREES // 8
        model.save_model(str(dest / f"block-{k}.cbm"))
        previous = model
        count.update(
            block=k, trees=model.tree_count_, seconds=time.perf_counter() - tic
        )
        bags.append(count)
        (dest / "progress.json").write_text(json.dumps(bags, indent=2) + "\n")
        print(count, flush=True)
    model.save_model(str(dest / "ranker.cbm"))
    n = sum(b["feeds"] for b in bags)
    r = sum(b["rows"] for b in bags)
    assert n == 3_144_046 and r == 24_657_359
    result = dict(
        feeds=n,
        rows=r,
        shards=512,
        trees=model.tree_count_,
        zero_overlap=True,
        blocks=bags,
        settings=settings,
    )
    (HERE / "stream512-fit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
