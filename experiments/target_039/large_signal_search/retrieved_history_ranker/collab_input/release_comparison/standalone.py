"""Score each frozen train-only graph forecast on every candidate of official validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ... import evaluate as ev
from .compare import HERE, REPORTS, tag


def main(step, models):
    if ev.sha(ev.DATA) != ev.DATA_SHA:
        raise ValueError("Official validation table changed")
    with np.load(ev.DATA) as packed:
        data = {key: packed[key] for key in ("f", "i", "y", "off", "t", *ev.GROUPS)}
    ev.validate_groups(data)
    f, i, y = (data[key] for key in ("f", "i", "y"))
    keys = pl.DataFrame(dict(feed_id=f, item_id=i))
    size = np.diff(data["off"])
    judge = ev.official_scorer()
    for model in models:
        name = tag(model, step)
        report = json.loads((REPORTS / f"{name}-metrics.json").read_text())
        file = Path(report["input_file"])
        digest = ev.sha(file)
        if report["input_sha256"] != digest or report["validation_sha256"] != ev.DATA_SHA:
            raise ValueError("Source scores or validation table differ from the frozen report")
        if model == "equal-z":
            proof = report["pool_provenance"]
            if (proof["variant"] != "source" or proof["pooled_sha"] != digest
                    or proof["model_lineage"]["seed_weights"] != [0.5, 0.5]):
                raise ValueError("Expected equal within-feed z-score pooling of two train-only seeds")
        else:
            proof = report["graph_provenance"]
            if set(proof) != {"forecast_sha", "source_sha"} or proof["forecast_sha"] != digest:
                raise ValueError("Only standalone source-checkpoint predictions are eligible")
        scores = ev.keyed_scores(file, keys)
        stats = ev.assess(scores, f, i, y, judge)
        # The unblended ranking must also equal the archived source ranking on each known period.
        for wave in ev.GROUPS:
            np.testing.assert_allclose(stats["ndcg"][data[wave]].mean(),
                                       report["waves"][wave]["standalone_ndcg"], atol=1e-12, rtol=0)
        payload = dict(model=name, train_only=True, split="all_official_val", feed_count=len(size),
                       candidate_rows=len(f), positives=int(y.sum()), ndcg=stats["summary"]["ndcg"],
                       raw_prediction_sha256=digest, data_sha256=ev.DATA_SHA)
        dest = HERE / f"standalone-all-val-{name}.json"
        if dest.exists() and json.loads(dest.read_text()) != payload:
            raise ValueError("A different full-validation result already exists")
        if not dest.exists():
            ev.write_report(dest, payload)
        print(name, "full official val standalone", payload["ndcg"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--step", type=int, required=True, choices=(80,128,256,512))
    cli.add_argument("--models", nargs="+", choices=("42","666","equal-z"), default=("42","666","equal-z"))
    args = cli.parse_args()
    main(args.step, args.models)
