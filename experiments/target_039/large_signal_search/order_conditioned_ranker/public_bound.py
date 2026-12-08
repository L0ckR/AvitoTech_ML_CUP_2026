"""Bound the change the released 120+ ranking can produce for any binary Public labels."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from .release import gate
from .stage import WORK
from ..choice_expert.evaluate import components, FIT_END, TUNE_END, ranked_metrics
from ..exact_covisits.recent.impact.measure import compare, TEST, PUBLIC_LAST
from ..exact_covisits.recent.release import arrays, apply, HERE as COV
from ..organic_choices.evaluate import baselines


HERE = Path(__file__).resolve().parent


def validation(weights, expected):
    raw, _, _, arch, _ = baselines()
    names = ["feed_id", "item_id", "timestamp", "target"]
    f, i, t, y = [raw[name].to_numpy() for name in names]
    keys, past, recent = arrays("val")
    assert keys.cast(raw.select(names[:2]).schema).equals(raw.select(names[:2]))
    known = json.loads((COV / "submission.json").read_text())["calibration"]
    parent = apply(arch["choice_release"], past, recent, f, known)
    with np.load(WORK / "val-scores.npz") as z:
        scores = gate(parent, z["real_random"] - z["real_logged"], *components(f), weights)
    result = {}
    for name, rows in (("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)):
        feed, item, target = f[rows], i[rows], y[rows]
        delta = (ranked_metrics(scores[rows], feed, item, target)[0]
                 - ranked_metrics(parent[rows], feed, item, target)[0])
        bounds, _, fields = compare(parent[rows], scores[rows], item, *components(feed))
        assert np.all(fields[:, 5] == 0) and np.all(delta <= bounds[:, 1] + 1e-12)
        np.testing.assert_allclose(delta.mean(), expected[name]["delta_all"], atol=1e-12, rtol=0)
        max_gain = bounds[:, 1].mean()
        result[name] = dict(real_delta=float(delta.mean()), max_delta=float(max_gain),
                            realized_fraction=float(delta.mean() / max_gain))
    return result


def main():
    receipt = json.loads((HERE / "submission.json").read_text())
    base = HERE.parent / "exact_covisits/recent" / receipt["parent_file"]
    proposed = HERE / receipt["file"]
    keys = ["feed_id", "item_id"]
    def read(path, expected_sha):
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected_sha
        return pl.read_parquet(path).sort(keys)
    old = read(base, receipt["parent_sha256"])
    new = read(proposed, receipt["sha256"])
    feeds = (pl.scan_parquet(str(TEST / "*.parquet")).filter(pl.col("timestamp") <= PUBLIC_LAST)
             .select("feed_id").collect())
    old = old.join(feeds, on="feed_id", how="semi", maintain_order="left")
    new = new.join(feeds, on="feed_id", how="semi", maintain_order="left")
    assert old.select(keys).equals(new.select(keys))
    start, size = components(old["feed_id"].to_numpy())
    assert len(start) == receipt["public"]["feeds"] and np.sum(size) == receipt["public"]["rows"]
    bounds, _, changes = compare(old["score"].to_numpy(), new["score"].to_numpy(),
                                 old["item_id"].to_numpy(), start, size)
    assert np.all(bounds[size < 120] == 0) and changes[:, 5].sum() == 0
    low, high = bounds.mean(0)
    known = receipt["parent_public"]
    result = dict(feeds=len(start), disputed_tie_feeds=int((changes[:, 2] > 0).sum()),
                  baseline_public=known, minimum_delta=float(low), maximum_delta=float(high),
                  upper_public_including_rounding=float(known + high + 1e-10),
                  gap_to_target=0.39-known, fraction_of_maximum_needed=float((0.39-known)/high),
                  validation=validation(receipt["weights"], receipt["validation_replay"]))
    (HERE / "public-bound.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
