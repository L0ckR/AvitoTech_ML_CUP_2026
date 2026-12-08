"""Calculate the attainable benefit if one could choose among 24 whole-group orders per slate."""

import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..choice_expert.evaluate import FIT_END, TUNE_END, components, ranked_metrics
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import HERE as COV, apply
from ..organic_choices.evaluate import baselines

HERE = Path(__file__).resolve().parent


def permuted_groups(g, b, f, it, starts, sizes):
    order = np.lexsort((it, -b, f))
    pct = np.empty(len(f), "i8")
    pct[order] = np.minimum(
        3,
        (4 * (np.arange(len(f)) - np.repeat(starts, sizes))) // np.repeat(sizes, sizes),
    )
    cell = np.repeat(np.arange(len(starts)), sizes) * 4 + pct
    rng = np.random.default_rng(83421)
    orig = np.argsort(cell, kind="stable")
    shuffled = np.lexsort((rng.random(len(f)), cell))
    result = np.empty_like(g)
    result[orig] = g[shuffled]
    code = cell * 4
    assert np.array_equal(np.bincount(code + g), np.bincount(code + result))
    return result


def evaluate(f, item, y, b, g):
    st, n = components(f)
    q = np.repeat(np.arange(len(n)), n)
    code = q * 4 + g
    cnt = np.bincount(code, minlength=4 * len(st)).reshape(-1, 4)
    order = np.lexsort((item, y, -b, code))
    freq = cnt.reshape(-1)
    inside = np.empty(len(f), "i4")
    inside[order] = np.arange(len(f)) - np.repeat(np.cumsum(freq) - freq, freq)
    discount = 1.0 / np.log2(np.arange(n.max()) + 2.0)
    idcg = np.r_[1.0, np.cumsum(discount)][np.add.reduceat(y.astype("i4"), st)]
    base, _ = ranked_metrics(b, f, item, y)
    best = base.copy()
    for seq in itertools.permutations(range(4)):
        skip = np.zeros_like(cnt)
        skip[:, seq] = np.cumsum(cnt[:, seq], axis=1) - cnt[:, seq]
        rank = inside + skip[q, g]
        alt = np.add.reduceat(discount[rank] * y, st) / idcg
        alt = np.where(np.add.reduceat(y.astype("i4"), st) == 0, 1.0, alt)
        best = np.maximum(best, alt)
    gain = best - base
    return {
        "feeds": len(st),
        "feeds_with_gain": int((gain > 1e-10).sum()),
        "base": float(base.mean()),
        "oracle": float(best.mean()),
        "gain": float(gain.mean()),
    }


def main():
    raw, _, _, models, _ = baselines()
    keys, old, new = arrays("val")
    assert keys.cast(raw.select("feed_id", "item_id").schema).equals(
        raw.select("feed_id", "item_id")
    )
    f, it, t, y = [
        raw[k].to_numpy() for k in ("feed_id", "item_id", "timestamp", "target")
    ]
    b = apply(
        models["choice_release"],
        old,
        new,
        f,
        json.loads((COV / "submission.json").read_text())["calibration"],
    )
    g = old.astype("i8") + 2 * new
    st, n = components(f)
    shuffled = permuted_groups(g, b, f, it, st, n)
    result = {
        w: {
            arm: evaluate(f[sel], it[sel], y[sel], b[sel], values[sel])
            for arm, values in [("real", g), ("shuffled", shuffled)]
        }
        for w, sel in [
            ("early", (t > FIT_END) & (t <= TUNE_END)),
            ("late", t > TUNE_END),
        ]
    }
    (HERE / "oracle.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
