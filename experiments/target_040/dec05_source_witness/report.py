"""Collect source selection, official held-out measurements and submission receipts."""

import json
from pathlib import Path
from .roster import OUT


def main():
    report = {
        k: json.loads((OUT / (k + ".json")).read_text())
        for k in (
            "roster",
            "inference",
            "source-results",
            "official",
            "residual/results",
            "trees/source",
            "trees/official",
        )
    }
    Path(__file__).with_name("results.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    o = report["official"]
    print(
        o["source_locked_candidate"],
        {
            k: [x["ndcg"]["source_chosen"] for x in z["waves"].values()]
            for k, z in o["transfers"].items()
        },
        o["test"],
        flush=True,
    )


if __name__ == "__main__":
    main()
