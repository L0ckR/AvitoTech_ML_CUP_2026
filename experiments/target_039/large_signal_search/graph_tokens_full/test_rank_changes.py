"""Count public-slate rank changes and bound their NDCG effect without evaluation labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..exact_covisits.recent.impact.measure import TEST, PUBLIC_LAST, KEYS, compare, aggregate
from ..exact_covisits.recent.release import OUT
from ..choice_expert.evaluate import components
from experiments.neural_fulltrain_20261117.compare import digest

HERE = Path(__file__).resolve().parent


def main(long_only=False):
    manifest = "long-submission.json" if long_only else "gain-replace-submission.json"
    receipt = json.loads((HERE / manifest).read_text())
    candidate = HERE / receipt["file"]
    assert digest(OUT) == receipt.get("public_parent_sha256",receipt.get("parent_sha256")) and digest(candidate) == receipt["sha256"]
    original, changed = [pl.read_parquet(p).sort(KEYS) for p in (OUT,candidate)]
    assert original.select(KEYS).equals(changed.select(KEYS))
    meta = pl.read_parquet(str(TEST / "*.parquet"), columns=["feed_id","timestamp"]).sort("feed_id")
    f = original["feed_id"].to_numpy()
    starts,sizes = components(f)
    assert np.array_equal(f[starts],meta["feed_id"].to_numpy())
    mask = meta["timestamp"].to_numpy() <= PUBLIC_LAST
    assert mask.sum() == 8580 and sizes[mask].sum() == 888896
    rows = np.repeat(mask,sizes)
    st,n = components(f[rows])
    bounds,outer,fields = compare(original["score"].to_numpy()[rows],changed["score"].to_numpy()[rows],
                                  original["item_id"].to_numpy()[rows],st,n)
    report = aggregate(bounds,outer,fields,n,np.ones(len(n),dtype=bool))
    out = "public-rank-changes-long.json" if long_only else "public-rank-changes.json"
    (HERE / out).write_text(json.dumps(report,indent=2)+"\n")
    print(report)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--long-only",action="store_true")
    main(parser.parse_args().long_only)
