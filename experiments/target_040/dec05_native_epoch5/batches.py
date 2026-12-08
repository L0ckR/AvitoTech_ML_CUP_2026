"""Reconstruct and freeze all six CE batch rosters without initializing CUDA."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from avito_ranker.training.finetune import user_folds

from ..dec05_e125_packed.panel import json_out
from ..dec05_native_ft.run import arrays
from ..dec05_native_lambdaloss.train import CE, plan
from ..fdx_pilot.adapt import temporal_split
from .prepare import OUT


def main():
    train, val, test, source, groups = arrays()
    u = val["user_id"].to_numpy()
    tu = test["user_id"].to_numpy()
    clean = ~np.isin(u, tu[tu > 0])
    _, ids, waves = temporal_split()
    assert len(ids) == 7492
    c = {
        "train": train,
        "source": source,
        "groups": groups,
        "val": SimpleNamespace(feed_sizes=val["M"].to_numpy()),
        "spec": json.loads((CE / "results.json").read_text())["protocol"],
    }
    cases = [("forward", ids, np.flatnonzero(waves["early"] | waves["late"]))]
    cases.extend(
        (f"fold{j}", fit[clean[fit]], held)
        for j, (fit, held) in enumerate(user_folds(u, 5))
    )
    record = {}
    for name, fit, held in cases:
        known = np.r_[tu[tu > 0], u[held][u[held] > 0]]
        assert not np.isin(u[fit], known).any()
        batches, seed, _, spec = plan(c, name, fit)
        record[name] = {
            k: spec[k]
            for k in (
                "vfit_sha256",
                "ordered_flat_fidx_sha256",
                "batch_sizes_sha256",
                "steps",
                "additional_slots",
            )
        }
        record[name].update(
            seed=seed,
            fit_feeds=len(fit),
            example_presentations=sum(map(len, batches)),
            held_feeds=len(held),
            known_overlap=0,
        )
    json_out(OUT / "batch-audit.json", record)
    json_out(Path(__file__).with_name("batch-audit.json"), record)
    print(
        {
            k: (v["steps"], v["example_presentations"], v["known_overlap"])
            for k, v in record.items()
        }
    )


if __name__ == "__main__":
    main()
