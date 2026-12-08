"""Score two fixed early-data training procedures on the same future buyers and dates."""
import json

import numpy as np

from . import external
from .train import WORK
from .. import evaluate as adaptation, run
from ... import evaluate as ev
from ...weight_average import after_fullft as reference, collect


def load_early(fold, seed, scope, keys, plan):
    part = plan["subsets"][f"early80_fold{fold}"]
    path = WORK / f"early-fold{fold}" / f"{seed}-{scope}.parquet"
    note = json.loads(path.with_suffix(".json").read_text())
    ids = keys["feed_id"].unique().to_numpy()
    if (note["mode"] != "early" or note["scope"] != scope or note["fold"] != fold or note["seed"] != seed
            or note["held_sha"] != run.ids_sha(ids) or note["held_feeds"] != len(ids) or note["held_rows"] != len(keys)
            or note["fit_sha"] != part["sha"] or note["fit_feeds"] != part["feeds"]
            or note["steps"] != part["four_epoch_steps"] or note["fit_random_seed"] != 1000*fold
            or note["feature_sha"] != ev.sha(run.HERE / "inputs-val.json") or note["source_sha"] != ev.sha(collect.frame(seed, 200))
            or note["protocol_sha"] != plan["protocol_sha"] or note["sha"] != ev.sha(path)
            or note["weights_sha"] != ev.sha(path.parent / f"adapted-{seed}.pt")):
        raise ValueError(f"Unexpected nested fit or validation predictions: {path}")
    return ev.keyed_scores(path, keys), note["sha"]


def evaluate():
    from . import early_keys

    labels, registered = early_keys.early_keys()
    early_keys.assemble(labels, registered)
    plan = json.loads((external.HERE / "plan.json").read_text())
    if plan["protocol_sha"] != ev.sha(external.HERE / "protocol.md"):
        raise ValueError("The nested temporal protocol differs from its registered roster")
    _, _, _, _, window, keys, full, raw, parent = external.scores()
    offsets = window["off"]
    judge = ev.official_scorer()
    size = np.diff(offsets)
    masks = {w:np.repeat(window[w], size) for w in ("early", "late")}
    members, digests, singles = {s:[] for s in collect.SEEDS}, {}, {}
    for fold in range(5):
        tuned, digests[fold] = {}, {}
        for seed in collect.SEEDS:
            tuned[seed], digests[fold][seed] = load_early(fold, seed, "outer", keys, plan)
            members[seed].append(tuned[seed])
        neural = adaptation.neural_score(raw, tuned, offsets)
        single = reference.half(parent, neural, offsets)
        singles[fold] = {w:ev.assess(single[take], *(window[k][take] for k in ("f","i","y")), judge)["summary"]["ndcg"]
                         for w,take in masks.items()}
    averages = {s:np.mean(members[s], axis=0, dtype="f4") for s in collect.SEEDS}
    neural = adaptation.neural_score(raw, averages, offsets)
    bag = reference.half(parent, neural, offsets)
    temporal = json.loads((run.HERE / "temporal.json").read_text())
    waves = {}
    for w, take in masks.items():
        metrics = external.compare(full[take], bag[take], *(window[k][take] for k in ("f","i","y")), judge)
        np.testing.assert_allclose(metrics["candidate"], temporal["waves"][w]["candidate"], rtol=0, atol=1e-12)
        mean = float(np.mean([item[w] for item in singles.values()]))
        waves[w] = dict(**metrics, mean_individual80=mean, bag_vs_mean_individual80=metrics["reference"]-mean)
    report = dict(waves=waves, meaning="Candidate: both models fit on all first 7533 feeds. Reference: five fits on 80% each per seed, averaged raw, same future feeds.",
                  full_beats_bag_both=all(m["delta"]>0 for m in waves.values()), individual80=singles,
                  native_predictions_sha=digests, reference_test_file_sha=reference.ISSUED_FT,
                  plan_sha=ev.sha(external.HERE / "plan.json"), protocol_sha=plan["protocol_sha"])
    ev.write_report(external.HERE / "ladder.json", report)
    print(json.dumps(waves, indent=2), flush=True)


if __name__ == "__main__":
    evaluate()
