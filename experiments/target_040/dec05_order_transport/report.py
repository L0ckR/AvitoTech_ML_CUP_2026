"""Collect measurements and test-file checksums from the completed runs."""

import json
from pathlib import Path
from .retrieve import OUT


def main():
    files = [
        "retrieval",
        "audit",
        "standalone",
        "position",
        "position-anchors",
        *[
            f"{s}-{kind}"
            for s in ("held", "val", "test")
            for kind in ("transfer", "anchors")
        ],
        *[
            f"{s}/results"
            for s in ("strict", "historical", "anchor-strict", "anchor-historical")
        ],
    ]
    report = {s: json.loads((OUT / (s + ".json")).read_text()) for s in files}
    target = Path(__file__).with_name("results.json")
    target.write_text(json.dumps(report, indent=2) + "\n")
    for tag in ("strict", "historical", "anchor-strict", "anchor-historical"):
        m = report[tag + "/results"]
        print(
            tag,
            {
                s: {k: round(p, 8) for k, p in v["ndcg"].items()}
                for s, v in m["waves"].items()
            },
            m["test"]["sha256"],
        )


if __name__ == "__main__":
    main()
