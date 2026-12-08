"""Empirical-Bayes correction from prior randomized exposures of exactly the same item."""

import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, layout
from ..dec04_readout.ridge import bootstrap, score, zscore
from ..dec04_signal.competition import load
from ..fdx_pilot import blend, verify
from .graph import OUT
from .fit import SOURCE
from .transfer import BASES

PRIOR = 0.5
WEIGHT = 0.5


class Counts:
    def __init__(self, size):
        self.clicks = np.zeros(size, "f4")
        self.uniform = np.zeros(size, "f4")
        self.expected = np.zeros(size, "f4")
        self.impr = np.zeros(size, "i4")

    def observe(self, ids, y, uniform, expected):
        np.add.at(self.clicks, ids, y)
        np.add.at(self.uniform, ids, uniform)
        np.add.at(self.expected, ids, expected)
        np.add.at(self.impr, ids, 1)

    def estimate(self, ids):
        clicks = self.clicks[ids]
        d0 = np.log((clicks + PRIOR) / (self.uniform[ids] + PRIOR)).clip(-2, 2)
        d1 = np.log((clicks + PRIOR) / (self.expected[ids] + PRIOR)).clip(-2, 2)
        return np.column_stack((d0, d1)), self.impr[ids] > 0


class SemanticCounts:
    """Shrink a secondary cluster's click residual toward its category."""

    def __init__(self, size):
        from ..dec04_signal.semantic import K

        self.width = K + 1
        self.category = Counts(54)
        self.cluster = Counts(size)

    def observe(self, ids, y, uniform, expected):
        self.cluster.observe(ids, y, uniform, expected)
        self.category.observe(ids // self.width, y, uniform, expected)

    def estimate(self, ids):
        cat = ids // self.width
        parent = (self.category.clicks[cat] + 8) / (self.category.expected[cat] + 8)
        child = (self.cluster.clicks[ids] + 8 * parent) / (
            self.cluster.expected[ids] + 8
        )
        return np.log(np.column_stack((parent, child))).clip(-2, 2), self.cluster.impr[
            ids
        ] > 0


def semantic_keys(split):
    from ..dec04_signal.semantic import bank, codes

    out = OUT / f"{split}-cluster.npy"
    if out.exists():
        return np.load(out)
    emb = bank(split)
    ix = load(split, "cand_emb_idx")
    cat = load(split, "cand_category_id")
    book = np.load(C / "dec04_signal/semantic-centroids.npy")
    result = np.empty(len(ix), "i2")
    for s in range(0, len(ix), 32768):
        end = slice(s, s + 32768)
        result[end] = codes(emb, ix[end], cat[end], book)
    np.save(out, result)
    return result


def main(mode, kind="repeated"):
    base_name, base_dir, files = BASES[mode]
    f, off, n, g = layout("val")
    ft, _, nt, gt = layout("test")
    y = load("val", "cand_target")
    u, fi, t = (f[k].to_numpy() for k in ("user_id", "feed_id", "timestamp"))
    tu = ft["user_id"].to_numpy()
    source = ~np.isin(u, tu[tu > 0])
    past = t <= validation.FIT_END
    early = ~past & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    assert min(ft["timestamp"].to_numpy()) > max(t)
    allow_time = source & past & ~np.isin(u, u[(~past) & (u > 0)])
    assert allow_time.sum() == 7492
    group = np.where(u > 0, u, -1 - fi.astype("i8"))
    un, iu = np.unique(group, return_inverse=True)
    fold = (np.random.default_rng(20261205).permutation(len(un)) % 5)[iu]
    val_ids = load("val", "cand_item_id")
    test_ids = load("test", "cand_item_id")
    if kind == "cohort":
        from ..dec04_signal.semantic import GROUPS

        vi, ti = semantic_keys("val"), semantic_keys("test")
        size = GROUPS
        table_type = SemanticCounts
        names = ("category", "cluster")
    else:
        _, enc = np.unique(np.r_[val_ids, test_ids], return_inverse=True)
        enc = enc.astype("i4")
        size = int(enc.max() + 1)
        vi, ti = np.split(enc, [len(val_ids)])
        del enc
        table_type = Counts
        names = ("uniform", "expected")
    folder, tag = SOURCE[mode]
    a = np.load(folder / f"{tag}-val.npy").astype("f8")
    count = np.add.reduceat(y, off)
    # Condition on how many positives the logged slate had. Future feeds never use this count.
    exp = np.exp(a - np.repeat(np.maximum.reduceat(a, off), n))
    exp *= np.repeat(count / np.add.reduceat(exp, off), n)
    uniform = np.repeat(count / n, n).astype("f4")
    exp = exp.astype("f4")

    def observe(table, valid):
        rr = valid[g]
        table.observe(vi[rr], y[rr], uniform[rr], exp[rr])

    # Coarsen timestamps so every source event strictly predates all queries in its bucket.
    boundary = np.unique(np.quantile(t, np.arange(1, 12) / 12, method="nearest"))
    bucket = np.searchsorted(boundary, t, side="left")
    d_oof = np.zeros((len(g), 2), "f4")
    seen_oof = np.zeros(len(g), bool)
    for k in range(5):
        h = table_type(size)
        train = source & (fold != k)
        assert not np.intersect1d(group[fold == k], group[train]).size
        for z in np.unique(bucket):
            which = bucket == z
            target = (which & (fold == k))[g]
            d_oof[target], seen_oof[target] = h.estimate(vi[target])
            observe(h, which & train)
    h = table_type(size)
    observe(h, allow_time)
    # 'temporal' is scored only on early and late. Avoid inappropriate in-sample values in the export.
    d_tm = np.zeros_like(d_oof)
    seen_tm = np.zeros_like(seen_oof)
    future = (~past)[g]
    d_tm[future], seen_tm[future] = h.estimate(vi[future])
    h = table_type(size)
    observe(h, source)
    dt, seen_test = h.estimate(ti)
    del h
    keys = np.column_stack((fi[g], val_ids))
    labels = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, keys
    )
    official, official_hash = validation.organizer_scorer(C / "baseline.zip")
    folder = OUT / mode
    folder.mkdir(parents=True, exist_ok=True)
    ans = dict(
        base=base_name,
        weight=WEIGHT,
        prior=8 if kind == "cohort" else PRIOR,
        official_sha256=official_hash,
        waves={},
    )
    for wave, stage, ix, mask, extra, seen in (
        ("early", "temporal", 1, early, d_tm, seen_tm),
        ("late", "temporal", 1, late, d_tm, seen_tm),
        ("all", "oof", 0, np.full(len(n), True), d_oof, seen_oof),
    ):
        base = np.load(base_dir / f"{files[ix]}.npy")
        z = zscore(base, n)
        pred = {
            "base": base,
            names[0]: z + WEIGHT * extra[:, 0],
            names[1]: z + WEIGHT * extra[:, 1],
        }
        raw = {}
        for name, p in pred.items():
            r = score(n, y, p)[mask]
            data = (
                labels.select("feed_id", "target")
                .with_columns(pl.Series("score", p))
                .filter(mask[g])
            )
            official_ndcg = official(data)["ndcg"]
            np.testing.assert_allclose(r.mean(), official_ndcg, atol=1.0e-10, rtol=0.0)
            raw[name] = r
            if name == names[1] and wave != "early":
                np.save(folder / f"{kind}-{stage}-val.npy", p)
        delta = raw[names[1]] - raw["base"]
        matched = raw[names[1]] - raw[names[0]]
        ans["waves"][wave] = dict(
            feeds=int(mask.sum()),
            rows=int(n[mask].sum()),
            covered=int(seen[mask[g]].sum()),
            ndcg={key: float(v.mean()) for key, v in raw.items()},
            delta=float(delta.mean()),
            ci95=bootstrap(delta, u[mask], fi[mask], 53854),
            control=names[0],
            delta_vs_control=float(matched.mean()),
            ci95_vs_control=bootstrap(matched, u[mask], fi[mask], 67671),
        )
    test = zscore(np.load(base_dir / f"{files[2]}.npy"), nt) + WEIGHT * dt[:, 1]
    test_keys = np.column_stack((ft["feed_id"].to_numpy()[gt], test_ids))
    np.save(folder / f"{kind}-test.npy", test)
    ans["test"] = dict(
        feeds=len(nt),
        covered=int(seen_test.sum()),
        **blend.serialize_submission(
            folder / f"{kind}-submission.parquet", test, test_keys, blend.TEMPLATE
        ),
    )
    (folder / f"{kind}.json").write_text(json.dumps(ans, indent=2) + "\n")
    print(
        mode,
        base_name,
        [
            (k, v["delta"], v["ndcg"], v["covered"] / v["rows"])
            for k, v in ans["waves"].items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    import sys

    for s in ("full", "ep2"):
        main(s, *(sys.argv[1:]))
