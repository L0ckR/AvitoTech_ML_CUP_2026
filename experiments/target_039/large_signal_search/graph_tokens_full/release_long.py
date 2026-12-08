"""Package the 120+ route of the graph ranker with the confirmed scores on other slates."""
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from ..exact_covisits.recent.release import OUT as PARENT
from ..exact_covisits.release.submit import choice

HERE = Path(__file__).resolve().parent
KEYS = ["feed_id", "item_id"]
OUT = HERE / "submission-graph-r02-42-666-120plus-preserve-covisits.parquet"


def main():
    candidate = json.loads((HERE/"gain-replace-submission.json").read_text())
    measured = json.loads((HERE/"gain-segments.json").read_text())
    source = HERE / candidate["file"]
    assert choice.digest(source) == candidate["sha256"]
    assert choice.digest(PARENT) == candidate["public_parent_sha256"]
    base, alternative, template = [pl.read_parquet(p) for p in (PARENT, source, choice.TEMPLATE)]
    assert base.schema == alternative.schema == template.schema == choice.SCHEMA
    assert base.select(KEYS).equals(alternative.select(KEYS)) and base.select(KEYS).equals(template.select(KEYS))
    picked = base.select(pl.len().over("feed_id") >= 120).to_series().to_numpy()
    mixed = np.where(picked, alternative["score"].to_numpy(), base["score"].to_numpy())
    assert mixed.dtype == np.float32 and np.isfinite(mixed).all()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        dest = Path(tmp)/"out.parquet"
        write_submission(base.with_columns(pl.Series("score",mixed)),choice.TEMPLATE,dest)
        back = pl.read_parquet(dest)
        assert back.schema == template.schema and back.select(KEYS).equals(template.select(KEYS))
        assert np.array_equal(mixed.view("u4"),back["score"].to_numpy().view("u4"))
        dest.replace(OUT)
    report = dict(file=OUT.name, sha256=choice.digest(OUT),
                  source_sha256=candidate["sha256"], parent_sha256=candidate["public_parent_sha256"],
                  template_sha256=choice.digest(choice.TEMPLATE),
                  total_rows=len(base), total_feeds=base["feed_id"].n_unique(),
                  graph_rows=int(picked.sum()), saved_rows=int((~picked).sum()),
                  graph_feeds=int(np.unique(base["feed_id"].to_numpy()[picked]).size),
                  candidate_threshold=120, allocation_selected_after_inspecting_official_waves=True)
    for w in ("early","late"):
        row=measured[w]["real_vs_incumbent"]
        report[w] = dict(all_feed_delta=row["long"]["raw_contribution"], segment=row["long"],
                         public_length_weighted_all_feed_delta=row["public_weights"]["long_contribution"],
                         against_shuffled_on_120plus=measured[w]["real_vs_shuffled"]["long"]["delta"],
                         against_zero_on_120plus=measured[w]["real_vs_zero"]["long"]["delta"])
    (HERE/"long-submission.json").write_text(json.dumps(report,indent=2)+"\n")
    print({key:report[key] for key in ("file","total_rows","graph_feeds","graph_rows","saved_rows","sha256")})

if __name__ == "__main__":
    main()
