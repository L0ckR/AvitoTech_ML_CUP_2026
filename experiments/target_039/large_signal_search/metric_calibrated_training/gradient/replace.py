"""Replace exactly one archived seed using the fixed adapted readout and the submitted graph recipe."""

import json
import numpy as np
import polars as pl
from .run import HERE, WORK, save, make_baseline, components, FIT_END, TUNE_END, R02, digest, official_scorer
from ...graph_tokens_full.evaluate import map_to_archive
from ...balanced_topic_trials.stage import current
from ...choice_expert.evaluate import ranked_metrics
from ...exact_covisits.recent.release import OUT


def main():
    data, protected, _, _ = make_baseline()
    f, i, y, t = (data[k] for k in ["f", "i", "y", "t"])
    held = t > FIT_END
    keys, published = current()
    np.testing.assert_array_equal(keys["feed_id"], f)
    np.testing.assert_array_equal(keys["item_id"], i)
    np.testing.assert_array_equal(protected[held], published[held])
    arc_path = R02 / "seed-666/validation_predictions.parquet"
    arc = pl.read_parquet(arc_path).sort("feed_id", "item_id")
    f, i, y, t, published = [np.asarray(v)[held] for v in (f, i, y, t, published)]
    ref = arc["score"].to_numpy()
    for a, k in [(f, "feed_id"), (i, "item_id"), (y, "target")]:
        np.testing.assert_array_equal(a, arc[k])
    stage = np.load(WORK / "adapted-stage.npz")
    np.testing.assert_array_equal(stage["score"][held], ref)
    fr = json.loads((HERE / "adapted-frozen.json").read_text())
    judge = official_scorer()
    values = {}
    changes = {}
    for arm in ["zero", "listnet", "expected_ndcg"]:
        alpha = 0 if arm == "zero" else fr["arms"][arm]["alpha"]
        added = 0 if arm == "zero" else stage[arm][held] * alpha
        score = (ref.astype("f8") + added).astype("f4")
        mapped = map_to_archive(score, ref, f, i)
        assert np.array_equal(np.sort(mapped), np.sort(ref))
        values[arm] = (published.astype("f8") + (mapped.astype("f8") - ref) / 3).astype("f4")
        changes[arm] = int(np.sum(mapped != ref))
    np.testing.assert_array_equal(values["zero"], published)
    res = {}
    for wave, m in [("early", t <= TUNE_END), ("late", t > TUNE_END)]:
        ff, ii, yy = f[m], i[m], y[m]
        runs = {}
        base, top = ranked_metrics(published[m], ff, ii, yy)
        a, n = components(ff)
        for arm, row in values.items():
            p = row[m]
            nd, nt = ranked_metrics(p, ff, ii, yy)
            official = judge(pl.DataFrame(dict(feed_id=ff, target=yy, score=p)))["ndcg"]
            np.testing.assert_allclose(official, nd.mean(), atol=1.0e-12, rtol=0)
            delta = nd - base
            runs[arm] = dict(
                ndcg=float(official),
                delta=float(delta.mean()),
                improved=int((delta > 1e-12).sum()),
                harmed=int((delta < -1e-12).sum()),
                first_fixed=int(((yy[nt] == 1) & (yy[top] == 0)).sum()),
                first_lost=int(((yy[nt] == 0) & (yy[top] == 1)).sum()),
                frozen_native_alpha=0.0 if arm == "zero" else fr["arms"][arm]["alpha"],
            )
        res[wave] = dict(feeds=len(a), arms=runs)
    receipt = json.loads((OUT.parent / "submission.json").read_text())
    assert digest(OUT) == receipt["sha256"]
    save(
        HERE / "replace.json",
        dict(
            submitted_incumbent_sha256=receipt["sha256"],
            archive_sha256=digest(arc_path),
            zero_changed_official_rows=int(np.sum(values["zero"] != published)),
            changed_archive_values=changes,
            waves=res,
        ),
    )
    print(res, flush=True)


if __name__ == "__main__":
    main()
