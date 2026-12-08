"""One frozen low-weight combination of the completed pilot arms."""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "experiments/leader_pilots_20261118"), str(ROOT / "experiments/neural_fulltrain_20261117"),
                str(ROOT / "experiments/neural_hypotheses_20261117"), str(ROOT)]
from assess import checked_validation, raw_validation
from compare import SEEDS, checked_scores, independent_ensemble, ordinal, per_feed_ndcg
from evaluate import write_submission
from joint_analysis import paired_statistics

OLD = Path("/tmp/avito-fulltrain/results/train-r02")
NEW = Path("/tmp/avito-fulltrain/leader-results/leader-pilots/runs")


def scores(expected, labeled):
    filename = "validation_predictions.parquet" if labeled else "submission.parquet"
    get = checked_validation if labeled else checked_scores
    frames = [get(OLD / f"seed-{s}" / filename, expected) for s in SEEDS]
    feeds, items = (frames[0][key].to_numpy() for key in ("feed_id","item_id"))
    original = independent_ensemble(frames)
    def rank(f):
        return ordinal(feeds, items, f["score"].to_numpy())
    a,b,c = map(rank,frames)
    common = 2*a + 4*b + 4*c
    ctrl, tail, hist = [rank(get(NEW / arm / filename, expected)) for arm in ("control","tail","history")]
    return original, ordinal(feeds, items, common + 2*ctrl), ordinal(feeds, items, common + tail + hist)


def main():
    base, per = raw_validation(Path("/tmp/avito-model-plan/real_val/impressions"))
    feeds, labels = (base[k].to_numpy() for k in ("feed_id","target"))
    arrays = scores(base, True)
    official = checked_validation(OLD / "ensemble-validation.parquet", base)
    np.testing.assert_array_equal(arrays[0], official["score"].to_numpy())
    values = [per_feed_ndcg(feeds, labels, arr)[1] for arr in arrays]
    out = {}
    selected = True
    for split, mask in (("tuning",per["tuning"].to_numpy()),("late",~per["tuning"].to_numpy())):
        record = {"ndcg":float(values[2][mask].mean())}
        for label, comp in zip(("original","placebo"), values[:2]):
            r = paired_statistics((values[2]-comp)[mask],per["user_cluster"].to_numpy()[mask])
            selected = selected and r["ci95"][0] > 0 and r["p_signflip_two_sided"] <= .05
            record[label] = r
        out[split] = record
    if selected:
        template = Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet")
        expected = checked_scores(OLD / "submission-ensemble.parquet")
        original, _, candidate = scores(expected,False)
        np.testing.assert_array_equal(original, expected["score"])
        write_submission(expected.with_columns(pl.Series("score",candidate)),template,
                         ROOT/"solution/submission-leader-pilot-blend.parquet")
    (HERE/"results.json").write_text(json.dumps({"selected":selected,"comparisons":out},indent=2)+"\n")
    print(json.dumps({s:[r[k]["delta_ndcg"] for k in ("original","placebo")] for s,r in out.items()}))


if __name__ == "__main__":
    main()
