"""Remove the frozen choice residual while preserving both co-visit bonuses and their units."""

import json

import numpy as np
import polars as pl

from .evaluate import arrays
from .release import HERE, apply
from ...choice_expert.evaluate import FIT_END, TUNE_END, official_scorer
from ...organic_choices.evaluate import baselines


def main():
    raw, _, anchor, baselines_by_name, choice_receipt = baselines()
    keys, old, recent = arrays("val")
    assert keys.cast(raw.select("feed_id", "item_id").schema).equals(raw.select("feed_id", "item_id"))
    frozen = json.loads((HERE / "submission.json").read_text())
    # Remove only the additive choice residual inside the released choice model.
    anchor_scale = choice_receipt["weights"]["personal_vs_intrinsic"]["base"]
    stripped = (anchor * anchor_scale).astype("f4")
    feed = raw["feed_id"].to_numpy()
    time = raw["timestamp"].to_numpy()
    scores = {
        "predecessor": baselines_by_name["public_predecessor"],
        "choice_only": baselines_by_name["choice_release"],
        "covisits_only": apply(stripped, old, recent, feed, frozen["calibration"]),
        "choice_and_covisits": apply(baselines_by_name["choice_release"], old, recent, feed, frozen["calibration"]),
    }
    judge = official_scorer()
    result = {}
    for period, mask in (("early", (time > FIT_END) & (time <= TUNE_END)), ("late", time > TUNE_END)):
        labels = raw.filter(pl.Series(mask)).select("feed_id", "target")
        def ndcg(prediction):
            return judge(labels.with_columns(pl.Series("score", prediction[mask])))["ndcg"]
        metrics = {name: ndcg(values) for name, values in scores.items()}
        # Casting to the original release precision can create a handful of ties.
        metrics["predecessor_logit_float32"] = ndcg(stripped)
        np.testing.assert_allclose(metrics["choice_and_covisits"], frozen["waves"][period]["choice_release"]["all"]["ndcg"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(metrics["predecessor"], frozen["waves"][period]["public_predecessor"]["all"]["baseline"], atol=1e-12, rtol=0)
        gain_alone = metrics["covisits_only"] - metrics["predecessor_logit_float32"]
        gain_after_choice = metrics["choice_and_covisits"] - metrics["choice_only"]
        result[period] = dict(feeds=labels["feed_id"].n_unique(), ndcg=metrics, gain_covisits_alone=gain_alone,
                              gain_covisits_after_choice=gain_after_choice, interaction=gain_after_choice-gain_alone,
                              removing_choice_from_release=metrics["covisits_only"]-metrics["choice_and_covisits"])
    (HERE / "choice-ablation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
