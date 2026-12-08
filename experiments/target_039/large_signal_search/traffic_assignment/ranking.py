"""Transfer matched order-free production selection to randomized choices on full official slates."""

import json
import numpy as np
import polars as pl
import lightgbm as lgb
from .stage import HERE, WORK
from .evaluate import FIT, LATE
from ...learner.fit import PREPARED
from ...production_policy_distillation.measure import FEATURES
from ..all_shards_boost.evaluate import raw_inputs, measure, blend
from ..choice_expert.evaluate import components
from ..full_list_sampling.evaluate import pairwise
from ..choice_expert.evaluate import FIT_END, TUNE_END


def main():
    rng = np.random.default_rng(832819)
    ftr = list(FEATURES)
    source = pl.scan_parquet(str(PREPARED / "train/*.parquet"))
    data = (
        pl.read_parquet(WORK / "posterior.parquet")
        .filter(pl.col("receiver") & (pl.col("n") <= 50) & (pl.col("timestamp") >= FIT))
        .sort("feed_id")
    )
    assert data["user_id"].n_unique() == len(data)
    choices = (
        source.filter(pl.col("feed_id").is_in(data["feed_id"].implode()))
        .select("feed_id", "target")
        .group_by("feed_id")
        .agg(pl.col("target").sum().alias("npositive"))
        .collect()
    )
    d = data.join(choices, on="feed_id", validate="1:1")
    assert len(d) == len(data)
    keys = ["day", "n", "npositive", "market", "menu_band"]
    d = d.with_columns(
        (pl.col("timestamp") // 86400).alias("day"),
        (pl.col("menu_score") * 4).cast(pl.Int8).alias("menu_band"),
        (pl.col("market_traffic_score") - pl.col("menu_score")).alias("priority"),
        pl.Series("shuffled", rng.random(len(d))),
    ).sort(
        [*keys, "priority", "feed_id"], descending=[False] * len(keys) + [True, False]
    )
    d = d.with_columns(
        pl.len().over(keys).alias("m"), pl.int_range(pl.len()).over(keys).alias("order")
    )
    d = d.with_columns(((pl.col("m") + 1) // 3).alias("k"))
    high = d.filter(pl.col("order") < pl.col("k"))
    other = (
        d.filter(pl.col("order") >= pl.col("k"))
        .sort(*keys, "shuffled")
        .with_columns(pl.int_range(pl.len()).over(keys).alias("ctrl_index"))
    )
    control = other.filter(pl.col("ctrl_index") < pl.col("k"))
    assert (
        high.group_by(keys)
        .len()
        .sort(keys)
        .equals(control.group_by(keys).len().sort(keys))
        and high.height >= 1000
    )
    val = pl.read_parquet(
        sorted((PREPARED / "val").glob("*.parquet")),
        columns=["feed_id", "item_id", *ftr],
    ).sort("feed_id", "item_id")
    raw, fit, base, _ = raw_inputs()
    assert val.select("feed_id", "item_id").equals(raw.select("feed_id", "item_id"))
    fid, item, y, t = [
        raw[k].to_numpy() for k in ["feed_id", "item_id", "target", "timestamp"]
    ]
    start, size = components(fid)
    seg = np.repeat((size >= 8) & (size <= 50), size)
    calibration = fit & seg
    xx = val.select(ftr).to_numpy(order="c")
    report = dict(
        eligible=len(d),
        matched_feeds_per_arm=len(high),
        fit_randomized=int(np.unique(fid[calibration]).size),
        arms={},
        official={},
    )
    arms = {}
    for tag, tab in [("selected", high), ("control", control)]:
        part = (
            source.filter(pl.col("feed_id").is_in(tab["feed_id"].implode()))
            .select("feed_id", "item_id", "target", *ftr)
            .sort("feed_id", "item_id")
            .collect()
        )
        assert part["feed_id"].n_unique() == len(tab) and len(part) == tab["n"].sum()
        npositive = part["target"].sum()
        assert npositive == tab["npositive"].sum()
        count = part.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()
        model = lgb.train(
            dict(
                objective="lambdarank",
                learning_rate=0.045,
                num_leaves=15,
                min_data_in_leaf=100,
                lambda_l2=4,
                num_threads=3,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
                seed=666,
            ),
            lgb.Dataset(
                part.select(ftr).to_numpy(order="c"),
                label=part["target"].to_numpy(),
                group=count,
                feature_name=ftr,
                categorical_feature=["category_id"],
            ),
            num_boost_round=112,
        )
        score = model.predict(xx, num_threads=3).astype(np.float32)
        arms[tag + "_standalone"] = score
        mix, coef = blend(base, score, y, fid, calibration)
        mix[~seg] = base[~seg]
        arms[tag] = mix
        order = {}
        for wave, m in [
            ("middle", pl.col("timestamp") < LATE),
            ("late", pl.col("timestamp") >= LATE),
        ]:
            sub = tab.filter(m)
            order[wave] = dict(
                n=len(sub),
                central80=sub["central80"].mean(),
                strong95=sub["strong95"].mean(),
                half_b_avg=sub["zb"].mean(),
                null_half_b_avg=sub["null_zb"].mean(),
                history_traffic_score=sub["market_traffic_score"].mean(),
                menu_score=sub["menu_score"].mean(),
            )
        report["arms"][tag] = dict(
            candidates=len(part),
            positives=npositive,
            coefficients=coef,
            measured_order=order,
        )
    assert (
        report["arms"]["selected"]["positives"]
        == report["arms"]["control"]["positives"]
    )
    metrics = measure(raw, base, arms)
    for wave, m in [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]:
        z = dict(metrics=metrics[wave], pairs={})
        for label, a, b in [
            ("selected_vs_control", arms["selected"], arms["control"]),
            (
                "standalone_vs_control",
                arms["selected_standalone"],
                arms["control_standalone"],
            ),
            ("selected_vs_best", arms["selected"], base),
        ]:
            z["pairs"][label] = {}
            for cohort, mask in [("all", m), ("short", m & seg)]:
                ix = np.flatnonzero(mask)
                z["pairs"][label][cohort] = pairwise(
                    a[ix], b[ix], fid[ix], item[ix], y[ix]
                )
        report["official"][wave] = z
    (HERE / "ranking.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "pairs",
        len(high),
        [
            (
                w,
                z["pairs"]["selected_vs_best"]["all"]["full_ndcg_delta"],
                z["pairs"]["selected_vs_control"]["all"]["full_ndcg_delta"],
            )
            for w, z in report["official"].items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    main()
