"""Consolidate the strictly nested outcomes with archived prediction hashes."""

import json
from pathlib import Path
import numpy as np
from experiments.target_040.dec04_readout.ridge import digest
from .catalog import OUT


def main():
    report = {
        "val_feeds": 14423,
        "forward_timefit_feeds": 7492,
        "early_feeds": 2069,
        "late_feeds": 4811,
        "numerical_features": 16,
        "market_features": 12,
        "priors": 23,
        "interactions": 6,
        "num_outer_folds": 5,
        "experiments": {},
    }
    dirs = {x.name: x for x in (OUT / "nested").iterdir() if x.is_dir()}
    dirs["original-fdx-listwise"] = OUT / "nested-original-fdx"
    for name, folder in dirs.items():
        d = json.loads((folder / "metrics.json").read_text())
        d["prediction_directory"] = str(folder)
        for arm, rec in d["arms"].items():
            for kind, count in (
                ("oof-val", 1389971),
                ("temporal-val", 1389971),
                ("test", 2904806),
            ):
                f = folder / f"{arm}-{kind}.npy"
                z = np.load(f, mmap_mode="r")
                assert (
                    z.shape == (count,)
                    and z.dtype == np.float32
                    and np.isfinite(z).all()
                )
                rec[f"{kind}-sha256"] = digest(f)
        report["experiments"][name] = d
    target = Path(__file__).with_name("nested-results.json")
    target.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
