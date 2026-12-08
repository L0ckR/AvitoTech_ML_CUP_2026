"""Check whether the official competitors add a signal to the current best public-scoring ensemble."""

import argparse, json
import numpy as np
import polars as pl
from .stage import HERE, WORK
from ..all_shards_boost.evaluate import raw_inputs
from ..cross_category_audience.evaluate import combine
from ..choice_expert.evaluate import FIT_END, TUNE_END, official_scorer
from ..full_list_sampling.evaluate import pairwise


def main():
    opt = argparse.ArgumentParser()
    opt.add_argument("arms", nargs="+")
    args = opt.parse_args()
    raw, fit, base, _ = raw_inputs()
    key = ["feed_id", "item_id"]
    f, i, t, y = [raw[k].to_numpy() for k in [*key, "timestamp", "target"]]
    models = {}
    cal = {}
    for k in args.arms:
        score = pl.read_parquet(WORK / (k + "-validation.parquet")).sort(key)
        assert raw.select(key).equals(score.select(key))
        s = score["score"].to_numpy().astype("f8")
        if k.startswith("neural"):
            s = np.log(s.clip(1e-10, 1.0 - 1e-10) / (1.0 - s).clip(1e-10, 1.0))
        models[k] = s
    strict_pair = [models[k] for k in ("catboost16", "neural16") if k in models]
    for k, v in list(models.items()):
        models[k], cal[k] = combine(base, [v], y, fit, f)
    if len(strict_pair) == 2:
        models["both"], cal["both"] = combine(base, strict_pair, y, fit, f)
    out = {}
    judge = official_scorer()
    for w, m in [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]:
        out[w] = {}
        for k, s in models.items():
            paired = pairwise(s[m], base[m], f[m], i[m], y[m])
            z = judge(pl.DataFrame(dict(feed_id=f[m], target=y[m], score=s[m])))["ndcg"]
            out[w][k] = dict(ndcg=z, **paired)
    (HERE / "blend.json").write_text(
        json.dumps(dict(arms=args.arms, coefficients=cal, waves=out), indent=2) + "\n"
    )
    print(
        {
            w: {k: round(v["full_ndcg_delta"], 7) for k, v in rr.items()}
            for w, rr in out.items()
        }
    )


if __name__ == "__main__":
    main()
