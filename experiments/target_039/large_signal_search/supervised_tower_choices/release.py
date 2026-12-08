"""Validate the transferred supervised tower increment on test against the competition template."""

import json
import tempfile
from pathlib import Path
import numpy as np
import polars as pl

from evaluate import write_submission
from experiments.neural_fulltrain_20261117.compare import digest
from ..exact_covisits.recent.release import OUT as INCUMBENT
from ..exact_covisits.release.submit import choice
from ..full_list_sampling.evaluate import apply_blend
from .stage import HERE, WORK


def main():
    r = json.loads((HERE / "evaluation.json").read_text())
    if not r["gate"]:
        print("Порог выпуска на ранней и поздней волнах не выполнен.")
        return
    incumbent_hash = digest(INCUMBENT)
    assert (
        incumbent_hash
        == "442ca90aec0cf03ea906cec5a29a2ce6e98f97021ad0d3e9e19bd1c9134938ac"
    )
    prior = pl.read_parquet(INCUMBENT).sort("feed_id", "item_id")
    test = WORK / "test"
    count = np.load(test / "size.npy")
    feed = np.repeat(np.load(test / "feed.npy"), count)
    item = np.load(test / "item.npy")
    assert len(count) == 28595 and len(prior) == len(feed) == 2904806
    np.testing.assert_array_equal(feed, prior["feed_id"])
    np.testing.assert_array_equal(item, prior["item_id"])
    native = np.load(WORK / "native-test.npy")
    real = np.load(WORK / "real-test.npy")
    s = apply_blend(
        prior["score"].to_numpy(), real - native, feed, r["coefficients"]["real_change"]
    )
    assert np.isfinite(s).all()
    frame = prior.select("feed_id", "item_id").with_columns(pl.Series("score", s))
    out = HERE / "submission-supervised-tower-choices.parquet"
    with tempfile.NamedTemporaryFile(dir=HERE, suffix=".parquet", delete=False) as fp:
        path = Path(fp.name)
    try:
        write_submission(frame, choice.TEMPLATE, path)
        back = pl.read_parquet(path)
        template = pl.read_parquet(choice.TEMPLATE)
        assert back.schema == template.schema and back.select(
            "feed_id", "item_id"
        ).equals(template.select("feed_id", "item_id"))
        np.testing.assert_array_equal(
            back.sort("feed_id", "item_id")["score"].to_numpy(), s
        )
        path.replace(out)
    finally:
        if path.exists():
            path.unlink()
    info = dict(
        name=out.name,
        sha256=digest(out),
        parent_sha256=incumbent_hash,
        rows=len(prior),
        feeds=len(count),
    )
    (HERE / "submission.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
