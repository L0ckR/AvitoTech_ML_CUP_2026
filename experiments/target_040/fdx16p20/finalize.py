"""Build the standalone public-best recipe from all 80 newly trained prediction arrays."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_flat
from avito_ranker.ensemble import build
from avito_ranker.ensemble.config import BRANCHES, SCORED_SPLITS, load_ensemble_config, member_file
from avito_ranker.ensemble.feeds import load_feed_index
from avito_ranker.ensemble.submission import check_against_sample
from avito_ranker.metrics import ndcg
from avito_ranker.paths import path

from evaluate import ranking_metrics
from .configure import RUN, UPSTREAM


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finish():
    config = load_ensemble_config(UPSTREAM / "configs/ensembles/fdx16p20_ps.toml")
    out = Path(__file__).resolve().parent / "result"
    if out.exists():
        raise FileExistsError(out)
    feeds = {s: load_feed_index(s) for s in SCORED_SPLITS}
    labels = read_flat("val", "cand_target")
    receipt = dict(ensemble=config.name, predictions={}, local_validation={}, public_ndcg=None)
    with TemporaryDirectory(dir=RUN) as links, TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        for m in config.members:
            source = (RUN / "legacy-tree/nn_x/w5/preds" if m in config.full_view
                      else path("outputs.runs") / "predictions")
            for branch in BRANCHES:
                for split in SCORED_SPLITS:
                    f = member_file(config, m, branch, split, source)
                    a = np.load(f, mmap_mode="r")
                    if a.shape != (feeds[split].n_rows,) or a.dtype != np.float32 or not np.isfinite(a).all():
                        raise ValueError(f"Invalid prediction array {f}")
                    os.link(f, Path(links) / f.name)
                    receipt["predictions"][f.name] = digest(f)
        assert len(receipt["predictions"]) == 80
        branches = build.build_ensemble(config, Path(links))
        for split in SCORED_SPLITS:
            raw = build.final_score(branches[split], feeds[split], config.finetuned_weight).astype(np.float32)
            np.save(staged / ("score-" + split + ".npy"), raw)
            if split == "val":
                for k, a in (("standalone", raw), ("train_only", branches[split].train_only),
                             ("finetuned_oof", branches[split].finetuned)):
                    upstream = ndcg(a, labels, feeds[split].offsets, feeds[split].sizes)
                    local = ranking_metrics(feeds[split].feed_of_row, labels, a)
                    np.testing.assert_allclose(local["ndcg"], upstream, rtol=0, atol=1e-12)
                    receipt["local_validation"][k] = local
        files = build.write_ensemble(config, branches, staged)
        submitted = pl.read_parquet(files[-1])
        check_against_sample(submitted, pl.read_parquet(path("data.raw") / "sample_submission.parquet"))
        if submitted.schema != {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}:
            raise ValueError("Unexpected submission schema")
        receipt["outputs"] = {f.name: digest(f) for f in staged.iterdir()}
        receipt["test_rows"] = len(submitted)
        receipt["test_feeds"] = feeds["test"].n_feeds
        (staged / "metrics.json").write_text(json.dumps(receipt, indent=2) + "\n")
        staged.rename(out)
    print(out, receipt["local_validation"], flush=True)


if __name__ == "__main__":
    finish()
