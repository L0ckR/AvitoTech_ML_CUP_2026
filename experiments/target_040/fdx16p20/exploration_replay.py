"""Replay the hosted exploration probabilities with the official train positions and local mixture."""
import json
from pathlib import Path

import numpy as np
from avito_ranker.features import exploration
from avito_ranker.paths import path

from .configure import RUN
from .storage import digest


def replay():
    receipt = json.loads((RUN/"cpu/exploration.json").read_text())
    probability = path("exploration.probability")
    if digest(probability) != receipt["probability_sha256"]:
        raise ValueError("The imported exploration probability file changed")
    with np.load(probability) as data:
        ids,z,share,hosted = (data[name] for name in ("fidx","z","gap_share","p_random"))
    if not np.array_equal(ids,np.arange(len(ids))) or any(a.shape!=ids.shape for a in (z,share,hosted)):
        raise ValueError("Incorrect train-feed alignment")
    local_share = exploration.gap_share().astype(np.float32)
    np.testing.assert_array_equal(share,local_share)
    local = exploration.mixture_posterior(z,local_share).astype(np.float32)
    np.testing.assert_array_equal(np.isnan(local),np.isnan(hosted))
    finite = np.isfinite(hosted)
    if not np.all(np.isfinite(local[finite])) or int(finite.sum())!=receipt["estimated_feeds"]:
        raise ValueError("Unexpected population for the fitted exploration probability")
    differences = np.abs(local[finite]-hosted[finite])
    result = dict(feeds=len(ids),estimated_feeds=int(finite.sum()),gap_share_equal=True,
                  max_probability_difference=float(differences.max()),
                  different_probabilities=int(np.count_nonzero(differences)),
                  source_sha256=receipt["probability_sha256"],proxy_sha256=receipt["proxy_sha256"])
    target = Path(__file__).with_name("kaggle-exploration-replay.json")
    tmp = target.with_suffix(".pending")
    tmp.write_text(json.dumps(result,indent=2)+"\n")
    tmp.replace(target)
    print(result,flush=True)


if __name__ == "__main__":
    replay()
