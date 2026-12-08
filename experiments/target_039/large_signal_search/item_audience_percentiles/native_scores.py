"""Measure absolute full NDCG of the learned corrections at their natural scale."""

import lightgbm as lgb
import numpy as np
from .bank import HERE, WORK, write
from .train import ARMS, features
from ..balanced_topic_trials.stage import current
from ..organic_choices.evaluate import baselines
from ..all_shards_boost.evaluate import measure


def main():
    gold = baselines()[0]
    keys, b = current()
    assert keys.equals(gold.select("feed_id", "item_id"))
    sc = {}
    for arm in ARMS:
        x = features("val", arm)
        source = (
            lgb.Booster(model_file=str(WORK / f"source-{arm}.txt"))
            .predict(x, num_threads=3)
            .astype("f4")
        )
        correction = (
            lgb.Booster(model_file=str(WORK / f"random-{arm}.txt"))
            .predict(np.column_stack((x, source)), num_threads=3)
            .astype("f4")
        )
        sc["production_" + arm] = source
        sc["random_" + arm] = b + correction
    result = measure(gold, b, sc)
    write(HERE / "native.json", result)
    print(
        {
            w: {k: v["delta"] for k, v in row["scores"].items()}
            for w, row in result.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
