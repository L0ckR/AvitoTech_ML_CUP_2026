"""Write a checked predictions file when the preselected importance blend improves both comparisons."""

import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from experiments.neural_fulltrain_20261117.compare import digest
from ..exact_covisits.recent.release import OUT as INCUMBENT
from ..exact_covisits.release.submit import choice
from .evaluate import HERE, apply_blend, checked_predictions, key_check


def main():
    metrics = json.loads((HERE / "evaluation.json").read_text())
    if not metrics["importance_wins_both"]:
        print("Both time slices must improve over the incumbent and naive blend.")
        return
    assert all(
        metrics["paired"][w][k]["full_ndcg_delta"] > 0
        for w in ("early", "late")
        for k in ("importance_blend_vs_incumbent", "importance_blend_vs_naive_blend")
    )
    incumbent_hash = digest(INCUMBENT)
    assert (
        incumbent_hash
        == "442ca90aec0cf03ea906cec5a29a2ce6e98f97021ad0d3e9e19bd1c9134938ac"
    )
    prior = pl.read_parquet(INCUMBENT).sort("feed_id", "item_id")
    key_receipt = key_check(prior, "test")
    assert key_receipt["feeds"] == 28595 and key_receipt["rows"] == 2_904_806
    raw, h = checked_predictions("importance", "test", len(prior))
    score = apply_blend(
        prior["score"].to_numpy(),
        raw,
        prior["feed_id"].to_numpy(),
        metrics["coefficients"]["importance"],
    )
    assert np.isfinite(score).all()
    out = HERE / "submission-full-list-importance-covisits.parquet"
    with tempfile.NamedTemporaryFile(dir=HERE, suffix=".parquet", delete=False) as fp:
        path = Path(fp.name)
    try:
        write_submission(
            prior.select("feed_id", "item_id").with_columns(pl.Series("score", score)),
            choice.TEMPLATE,
            path,
        )
        back = pl.read_parquet(path)
        template = pl.read_parquet(choice.TEMPLATE)
        assert back.schema == template.schema and back.select(
            "feed_id", "item_id"
        ).equals(template.select("feed_id", "item_id"))
        np.testing.assert_array_equal(
            back.sort("feed_id", "item_id")["score"].to_numpy(), score
        )
        path.replace(out)
    finally:
        if path.exists():
            path.unlink()
    receipt = dict(
        file=out.name,
        sha256=digest(out),
        incumbent=incumbent_hash,
        test_predictions=h,
        **key_receipt,
    )
    (HERE / "submission.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
