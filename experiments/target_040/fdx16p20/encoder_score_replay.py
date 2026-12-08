"""Replay the real hosted checkpoint probe against the local competition data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.features.trajectory_encoder.files import SCORE_KEYS

from .configure import CACHE, UPSTREAM
from .kaggle_inputs import write_json
from .kaggle_package import WORK
from .kaggle_scores import checkpoint_check
from .storage import digest


def local():
    output = WORK/"local-score-check"
    output.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    with TemporaryDirectory(dir=WORK) as temp:
        root = Path(temp)
        source,mounts,scratch = (root/k for k in ("source","mounts","scratch"))
        scratch.mkdir()
        (source/"configs").mkdir(parents=True)
        (source/"configs/recipes").symlink_to(UPSTREAM/"configs/recipes",target_is_directory=True)
        (source/"initial-id64.json").symlink_to(Path(__file__).with_name("kaggle-initial-id64.json"))
        for label,folder in (("corpus","corpus-dataset"),("base","checkpoint-dataset")):
            dest = mounts/label
            dest.mkdir(parents=True)
            for f in (WORK/folder).iterdir():
                if f.name!="dataset-metadata.json":
                    (dest/f.name).symlink_to(f.resolve(strict=True))
        flat = mounts/"trajectory"
        flat.mkdir()
        trajectory = next((WORK/"trajectory-receipt").rglob("fdx-trajectory-flat.json"))
        (flat/trajectory.name).symlink_to(trajectory)
        (flat/"test").symlink_to(CACHE/"reference-inputs/flat/test",target_is_directory=True)
        os.environ.update(FDX_TRAJECTORY_SHA=digest(trajectory),FDX_BASE_SHA=digest(mounts/"base/current.json"),
                          FDX_CORPUS_SHA=digest(mounts/"corpus/fdx-corpus.json"))
        checkpoint_check(mounts,scratch,output,source)


def compare(hosted):
    folders = (WORK/"local-score-check",hosted)
    receipts = [json.loads((p/"fdx-score-check.json").read_text()) for p in folders]
    for key in ("checkpoint_step","checkpoint_sha256","model","content","feeds","rows","candidate_rows_sha256"):
        if receipts[0][key]!=receipts[1][key]:
            raise ValueError(f"Different {key} across local and hosted scoring checks")
    arrays = [f/"reference-scores.npz" for f in folders]
    for file,record in zip(arrays,receipts,strict=True):
        if digest(file)!=record["reference_file_sha256"]:
            raise ValueError(f"Changed score fixture {file}")
    differences = {}
    with np.load(arrays[0]) as a,np.load(arrays[1]) as b:
        for key in ("fidx","candidate_rows"):
            np.testing.assert_array_equal(a[key],b[key])
        lengths=read_feeds("test")["M"].to_numpy()[a["fidx"]]
        if int(lengths.sum())!=len(a["candidate_rows"]):
            raise ValueError("Real test lengths differ from the returned predictions")
        ends=np.cumsum(lengths,dtype=np.int64)
        for key in SCORE_KEYS:
            x,y = a[key],b[key]
            for values,receipt in zip((x,y),receipts,strict=True):
                if (values.shape!=a["candidate_rows"].shape or values.dtype!=np.float32 or
                        hashlib.sha256(values.tobytes()).hexdigest()!=receipt["scores"][key]["reference_sha256"]):
                    raise ValueError(f"Unexpected native {key} vector")
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Nonfinite {key} scores")
            if key in ("hmax32","hmax8","idmax32"):
                np.testing.assert_array_equal(x==-2,y==-2)
            err = np.abs(x-y)
            reordered=changed_first=0
            for lo,hi in zip(ends-lengths,ends,strict=True):
                left=np.argsort(-x[lo:hi],kind="stable")
                right=np.argsort(-y[lo:hi],kind="stable")
                reordered+=int(not np.array_equal(left,right))
                changed_first+=int(left[0]!=right[0])
            differences[key] = dict(max_abs=float(err.max()),mean_abs=float(err.mean()),different=int((err!=0).sum()),
                                    reordered_feeds=reordered,changed_first_item_feeds=changed_first)
    report = dict(local=receipts[0],hosted=receipts[1],between_native_cpu_scorers=differences)
    target = Path(__file__).with_name("kaggle-score-replay.json")
    write_json(target,report)
    print(differences,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hosted",type=Path)
    args = parser.parse_args()
    if args.hosted:
        compare(args.hosted)
    else:
        local()
