"""Export the prespecified SID replacement for a separately labeled Public experiment."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent / "neural_fulltrain_20261117")]
from compare import KEYS, checked_scores, digest, independent_ensemble
from evaluate import write_submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=Path("/tmp/avito-fulltrain/results/train-r02"))
    parser.add_argument("--runs", type=Path, default=Path("/tmp/avito-fulltrain/sid-results/sid-pilot/runs"))
    parser.add_argument("--template", type=Path, default=Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet"))
    parser.add_argument("--verified", type=Path, default=ROOT / "solution/sid-prefix-pilot-20261118")
    args = parser.parse_args()
    report = json.loads((args.verified / "report.json").read_text())
    if not (args.verified / "verification.json").is_file() or report["state"] != "completed":
        raise ValueError("Complete independent replay required")
    reference = checked_scores(args.main / "submission-ensemble.parquet")
    if digest(args.main / "submission-ensemble.parquet") != report["r02_hashes"]["submission-ensemble.parquet"]:
        raise ValueError("Wrong submitted r02")
    sources = [args.runs / "semantic/submission.parquet", *(args.main / f"seed-{s}/submission.parquet" for s in (42,2026))]
    if digest(sources[0]) != report["inputs"]["semantic"]["sha256"]["submission.parquet"]:
        raise ValueError("Wrong SID prediction file")
    originals = [checked_scores(args.main/f"seed-{s}/submission.parquet", reference) for s in (666,42,2026)]
    np.testing.assert_array_equal(independent_ensemble(originals), reference["score"].to_numpy())
    proposed = independent_ensemble([checked_scores(sources[0],reference),*originals[1:]])
    frame = reference.select(KEYS).with_columns(pl.Series("score",proposed))
    dest = args.verified / "experimental"
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as scratch:
        path = Path(scratch) / "submission-sid-prefix-ensemble.parquet"
        write_submission(frame,args.template,path)
        actual = checked_scores(path,reference)
        np.testing.assert_array_equal(actual["score"],proposed)
        old_scores = reference["score"].to_numpy()
        groups = actual["feed_id"].to_numpy()
        first = np.r_[0,np.flatnonzero(np.diff(groups))+1]
        n = np.diff(np.r_[first,len(groups)])
        if len(proposed) != 2904806 or len(n) != 28595:
            raise ValueError("Incomplete test candidate keys")
        sizes = np.repeat(n,n)
        changed_top = int(np.sum((proposed==sizes) & (old_scores!=sizes)))
        file_sha = digest(path)
        public_score = None
        receipt = HERE / "public-result.json"
        if receipt.is_file():
            public = json.loads(receipt.read_text())
            if public["status"] == "Success" and public["local_sha256"] == file_sha and public["filename"] == path.name:
                public_score = float(public["public_ndcg"])
        result = {"status":"experimental_only", "formally_selected":report["selected"], "public_score":public_score,
                  "sources":[{"path":str(p),"sha256":digest(p)} for p in sources],
                  "recipe":"Predefined equal ordinal rank mean, SID seed666 plus unchanged original seed42/2026",
                  "file":path.name,"file_sha256":file_sha,"test_rows":len(proposed),"test_feeds":len(n),
                  "changed_rank_rows":int((proposed!=old_scores).sum()),"changed_top1_feeds":changed_top}
        os.replace(path,dest/path.name)
        (dest/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps({k:v for k,v in result.items() if k!="sources"}))


if __name__=="__main__":
    main()
