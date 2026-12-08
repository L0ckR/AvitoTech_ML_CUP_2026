"""Describe decisions between group heads in the completed, frozen whole-list replay."""

from itertools import combinations
import json

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.personal_group_choice.evaluate import GROUPS, HERE, KEYS, PREDICTIONS, read_frozen
from experiments.target_039.production_policy_distillation.within_route.measure import load_reference


def main():
    report = json.loads((HERE / "results.json").read_text())
    predictions, all_arms = read_frozen(PREDICTIONS)
    if digest(PREDICTIONS) not in report["sha256"].values():
        raise ValueError("Predictions differ from the independent metric evaluation")
    ref, *_ = load_reference()
    grouped = pl.scan_parquet(GROUPS).filter(pl.col("wave") > 0).collect().sort(KEYS)
    if not ref.select(KEYS).equals(predictions.select(KEYS)) or not ref.select(KEYS).equals(grouped.select(KEYS)):
        raise ValueError("Candidate identity mismatch")
    feed, item, y = (ref[col].to_numpy() for col in [*KEYS, "target"])
    _, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    arms = ["r02", *[arm for arm in all_arms if not arm.endswith("_fixed")]]
    values = {"r02":-predictions["r02_rank"].to_numpy()}
    values.update({arm:ordinal(feed,item,predictions[arm]) for arm in arms if arm != "r02"})
    order = np.lexsort((predictions["r02_rank"].to_numpy(), feed))
    groups = grouped["group_key"].to_numpy()
    wave = grouped["wave"].to_numpy()
    summary = {}
    for w in (1,2):
        take = np.flatnonzero(wave[starts] == w)
        comparisons = []
        for i in take:
            slate = order[starts[i]:starts[i]+sizes[i]]
            identifiers, first, index = np.unique(groups[slate], return_index=True, return_inverse=True)
            positive_group = np.bincount(index, weights=y[slate], minlength=len(identifiers)) > 0
            for a,b in combinations(np.argsort(first)[:5],2):
                ha,hb = slate[first[a]],slate[first[b]]
                if y[ha] and not positive_group[b]:
                    comparisons.append((ha,hb))
                elif y[hb] and not positive_group[a]:
                    comparisons.append((hb,ha))
        positive, negative = np.asarray(comparisons,dtype=np.int64).T
        correct = {arm:values[arm][positive] > values[arm][negative] for arm in arms}
        summary["early" if w==1 else "late"] = {
            "pairs":len(positive),"feeds":int(np.unique(feed[positive]).size),
            "correct":{arm:int(chosen.sum()) for arm,chosen in correct.items()},
            "accuracy":{arm:float(chosen.mean()) for arm,chosen in correct.items()},
            "signal_vs":{arm:{"corrected":int((correct["signal"] & ~chosen).sum()),
                              "spoiled":int((~correct["signal"] & chosen).sum())}
                         for arm,chosen in correct.items() if arm != "signal"},
        }
    out = {"description":"The head with an observed action versus a group with zero marked candidates, "
                        "among the first five distinct r02 groups. Uses final head ordering. One feed "
                        "can yield several pairs. Full NDCG is computed separately across all feeds.",
           "predictions_sha256":digest(PREDICTIONS),"waves":summary}
    (HERE/"duel_replay.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
