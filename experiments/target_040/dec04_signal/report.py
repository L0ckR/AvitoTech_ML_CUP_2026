"""Collect paired comparisons, candidate provenance, and an official-score check."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from experiments.target_040.validation import (
    FIT_END,
    TUNE_END,
    organizer_scorer,
    read_labels,
)
from experiments.target_040.aligned_history.compare import bootstrap
from .competition import CACHE, FLAT, RAW, OUT, load
from .collaborative import DISK
from .fit import metric

RUNS = {
    "sem20": CACHE / "fdx-20pct/fdx-val.npy",
    "semfull": CACHE / "fdx-pilot-all/fdx-val.npy",
    "semstack": CACHE / "dec04_stack/residual-val.npy",
    "exactfull": CACHE / "fdx-pilot-all/fdx-val.npy",
    "exactstack": CACHE / "dec04_stack/residual-val.npy",
    "graphfull": CACHE / "fdx-pilot-all/fdx-val.npy",
    "graph20": CACHE / "fdx-20pct/fdx-val.npy",
    "graphstack": CACHE / "dec04_stack/residual-val.npy",
    "afffull": CACHE / "fdx-pilot-all/fdx-val.npy",
    "affstack": CACHE / "dec04_stack/residual-val.npy",
}


RUNS.update(
    {
        tag: CACHE / "dec04_neural/content/source-val.npy"
        for tag in (
            "semstrict",
            "affstrict",
            "graphstrict",
            "hybridtree",
            "exactstrict",
        )
    }
)


def main():
    v = pl.read_parquet(FLAT / "val" / "feeds.parquet")
    f = v["feed_id"].to_numpy()
    u = v["user_id"].to_numpy()
    ts = v["timestamp"].to_numpy()
    count = v["M"].to_numpy()
    y = load("val", "cand_target")
    perrow = pl.DataFrame(
        {
            "feed_id": np.repeat(f, count),
            "item_id": load("val", "cand_item_id"),
            "target": y,
        }
    )
    labels = (
        read_labels(RAW)
        .select("feed_id", "item_id", "target")
        .sort(["feed_id", "item_id"])
    )
    assert perrow.sort(["feed_id", "item_id"]).equals(labels)
    waves = {
        "all": np.ones_like(ts, dtype=bool),
        "early": (ts > FIT_END) & (ts <= TUNE_END),
        "late": ts > TUNE_END,
    }
    bases = {}
    scores = {}
    scorer, signature = organizer_scorer(CACHE / "baseline.zip")
    for tag, parent in RUNS.items():
        if not (OUT / (tag + "-test.npy")).exists():
            continue
        reference = bases.setdefault(parent, metric(v, y, np.load(parent)))
        a = np.load(OUT / (tag + "-val.npy"))
        actual = metric(v, y, a)
        delta = actual - reference
        testpath = OUT / (tag + "-test.npy")
        dt = np.load(testpath, mmap_mode="r")
        assert dt.shape == (2904806,) and np.isfinite(dt).all()
        d = {}
        for k, m in waves.items():
            d[k] = {
                "n": int(m.sum()),
                "ndcg": float(actual[m].mean()),
                "delta": float(delta[m].mean()),
                "user_paired_ci95": bootstrap(delta[m], u[m], f[m], 20261204),
            }
        with testpath.open("rb") as fp:
            sha = hashlib.file_digest(fp, "sha256").hexdigest()
        scores[tag] = {
            "reference": str(parent),
            "test_predictions_sha256": sha,
            "waves": d,
        }
        if tag in (
            "semfull",
            "semstack",
            "afffull",
            "affstack",
            "semstrict",
            "affstrict",
            "graphstrict",
            "hybridtree",
            "exactstrict",
            "exactfull",
            "exactstack",
        ):
            official = scorer(perrow.with_columns(pl.Series("score", a)))
            np.testing.assert_allclose(
                official["ndcg"], d["all"]["ndcg"], rtol=0, atol=1.0e-10
            )
            scores[tag]["official"] = official
    card = {
        "semantic_train": json.loads((OUT / "semantic-receipt.json").read_text()),
        "graph_train": json.loads((DISK / "receipt.json").read_text()),
        "validation": scores,
        "organizer_scorer_sha256": signature,
        "scope": "New statistics restricted to common 630241 whole feeds. Frozen full/20% and stack baselines shown with explicit provenance. Coefficients fit on early randomized validation period OOF by buyer. Later candidates excluded from fits. Selector uses early period only. No ODS for these candidates.",
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(card, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
