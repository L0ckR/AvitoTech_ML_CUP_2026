"""Build the selected test file after independent source and randomized controls are measured."""

from pathlib import Path
import json
import tempfile
import numpy as np
import polars as pl
from catboost import CatBoostRanker

from evaluate import write_submission
from ..exact_covisits.recent.release import OUT as INCUMBENT
from ..exact_covisits.release.submit import choice
from ..choice_expert.evaluate import centered, components
from .evaluate import native
from .stage import HERE, WORK, stage


def main():
    with (HERE / "gpu-all512-all.json").open() as fp:
        full = json.load(fp)
    with (HERE / "gpu-control64-all.json").open() as fp:
        control = json.load(fp)
    with (HERE / "no_source-all.json").open() as fp:
        null = json.load(fp)
    passed = {}
    for arm in ("direct", "adapted"):
        gates = []
        for w in ("early", "late"):
            x = full["waves"][w]["scores"][arm]["delta"]
            gates.append(
                x
                > max(
                    0,
                    control["waves"][w]["scores"][arm]["delta"],
                    null["waves"][w]["scores"][arm]["delta"],
                )
            )
        passed[arm] = all(gates)
    if not any(passed.values()):
        print("No arm passed both waves and controls.")
        return
    name = "direct" if passed["direct"] else "adapted"
    if (
        passed["adapted"]
        and full["adaptation"]["weight"] > 0
        and all(
            full["waves"][w]["scores"]["adapted"]["ndcg"]
            > full["waves"][w]["scores"]["direct"]["ndcg"]
            for w in ("early", "late")
        )
    ):
        name = "adapted"
    if not (WORK / "test/done").exists():
        stage("test")
    f = np.repeat(
        np.load(WORK / "test/feed.npy"), np.diff(np.load(WORK / "test/offsets.npy"))
    )
    item = np.load(WORK / "test/item.npy")
    prior = pl.read_parquet(INCUMBENT).sort("feed_id", "item_id")
    assert (
        choice.digest(INCUMBENT)
        == "442ca90aec0cf03ea906cec5a29a2ce6e98f97021ad0d3e9e19bd1c9134938ac"
    )
    assert np.array_equal(prior["feed_id"], f) and np.array_equal(
        prior["item_id"], item
    )
    base = prior["score"].to_numpy()
    x = np.load(WORK / "test/x.npy", mmap_mode="r")
    s = native("gpu-all512", x)
    st, sz = components(f)
    coeff = full["coef"]
    z = (
        np.column_stack(
            (base.astype(float), centered(s.astype(float), st, sz) / coeff["scale"][0])
        )
        @ np.asarray(coeff["coef"])
    ).astype("f4")
    if name == "adapted":
        m = CatBoostRanker().load_model(str(WORK / "gpu-all512/adaptation.cbm"))
        extra = m.predict(np.column_stack((x, base, s)), thread_count=4).astype("f4")
        z = (z + full["adaptation"]["weight"] * extra).astype("f4")
    assert np.isfinite(z).all() and len(f) == 2_904_806 and len(st) == 28_595
    out = HERE / ("submission-all-shards-choice-catboost-" + name + ".parquet")
    with tempfile.NamedTemporaryFile(dir=HERE, suffix=".parquet", delete=False) as h:
        p = Path(h.name)
    try:
        write_submission(
            prior.select("feed_id", "item_id").with_columns(pl.Series("score", z)),
            choice.TEMPLATE,
            p,
        )
        check = pl.read_parquet(p)
        sample = pl.read_parquet(choice.TEMPLATE)
        assert check.schema == sample.schema and check.select(
            "feed_id", "item_id"
        ).equals(sample.select("feed_id", "item_id"))
        np.testing.assert_array_equal(check.sort("feed_id", "item_id")["score"], z)
        p.replace(out)
    finally:
        if p.exists():
            p.unlink()
    report = dict(
        selected=name,
        sha256=choice.digest(out),
        file=out.name,
        rows=len(f),
        feeds=len(st),
        gates=passed,
    )
    (HERE / "release.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
