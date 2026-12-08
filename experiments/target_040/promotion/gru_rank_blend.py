"""Build the 3:1 rank blend of the issued LambdaMART and its GRU-512 variant."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from evaluate import blend_rank_predictions, write_submission
from .. import validation


CACHE = Path(".cache/target040")
ROOT = Path(__file__).resolve().parents[1]
KEYS = validation.KEYS


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def bootstrap(frame):
    users = frame["user_id"].to_numpy().astype(np.int64)
    groups = np.where(users>0,users,-1-frame["feed_id"].to_numpy())
    _,codes = np.unique(groups,return_inverse=True)
    dif = (frame["ndcg"]-frame["parent"]).to_numpy()
    sums = np.bincount(codes,weights=dif)
    counts = np.bincount(codes)
    rng = np.random.default_rng(20261122)
    draws = []
    for _ in range(64):
        idx = rng.integers(len(sums),size=(64,len(sums)))
        draws.extend(sums[idx].sum(axis=1)/counts[idx].sum(axis=1))
    return dict(feeds=len(frame),delta=float(dif.mean()),user_cluster_ci95=np.quantile(draws,[.025,.975]).tolist())


def winners(table):
    return (table.sort(["feed_id","score","item_id"],descending=[False,True,False])
            .group_by("feed_id",maintain_order=True).agg(pl.col("item_id").first()).sort("feed_id"))


def run():
    raw = CACHE/"raw/competition"
    dirs = [CACHE/f"tree-mixture-544-{suffix}graph-student64-target-mix" for suffix in ("","gru512-")]
    parents = []
    for folder,step in zip(dirs,(256,512),strict=True):
        recipe = json.loads((folder/"recipe.json").read_text())
        receipt = json.loads((folder/"test.json").read_text())
        if (recipe["identity"]["sources"]["gru"]["step"]!=step or recipe["model_sha"]!=receipt["model_sha256"]
                or sha(folder/"val.parquet")!=receipt["matching_val_sha"] or receipt["matching_val_sha"]!=recipe["val_sha"]
                or sha(folder/"test.parquet")!=receipt["prediction_sha256"]):
            raise ValueError(f"Changed validation or test parent {folder}")
        parents.append(dict(run=folder.name,gru_step=step,test_sha256=receipt["prediction_sha256"],
                            validation_sha256=recipe["val_sha"]))
    public = json.loads((ROOT/"full_graph/public-lambdamart-testmix-graph512-student64.json").read_text())
    if parents[0]["test_sha256"]!=public["downloaded_ods_sha256"]:
        raise ValueError("Wrong public LambdaMART parent")
    def blend(split):
        a,b = (pl.read_parquet(folder/(split+".parquet")) for folder in dirs)
        return blend_rank_predictions(b,a,.75)

    cache = CACHE/"blend-lambdamart75-gru51225"
    cache.mkdir(exist_ok=True)
    val = cache/"val.parquet"
    scores = blend("val")
    scores.write_parquet(val,compression="zstd")
    metrics = validation.evaluate(raw,val,None,official_zip=CACHE/"baseline.zip")
    labels = validation.read_labels(raw)
    child = validation.per_feed(validation.align(labels,scores))
    parent = validation.per_feed(validation.align(labels,pl.read_parquet(dirs[0]/"val.parquet")))
    users = pl.read_parquet(sorted((raw/"val/impressions").glob("*.parquet")),columns=["feed_id","user_id"])
    paired = (child.join(parent.select("feed_id",pl.col("ndcg").alias("parent")),on="feed_id",validate="1:1")
              .join(users.with_columns(pl.col("feed_id").cast(pl.Int64)),on="feed_id",validate="1:1"))
    if paired.height!=14423:
        raise ValueError("Incomplete validation pairs")
    ts = paired["timestamp"]
    groups = dict(all=paired,early=paired.filter((ts>validation.FIT_END)&(ts<=validation.TUNE_END)),
                  late=paired.filter(ts>validation.TUNE_END))
    comparison = {name:bootstrap(frame) for name,frame in groups.items()}
    dest = ROOT/"full_graph/submission-blend-lambdamart75-gru51225.parquet"
    template = raw/"sample_submission.parquet"
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp)/dest.name
        write_submission(blend("test"),template,staged)
        test = pl.read_parquet(staged)
        if (not test.select(KEYS).equals(pl.read_parquet(template,columns=KEYS)) or test.height!=2904806
                or test.select(KEYS).is_duplicated().any() or test["feed_id"].n_unique()!=28595
                or not test["score"].is_finite().all() or test["score"].dtype!=pl.Float32):
            raise ValueError("Test output differs from the official template")
        top = winners(test)
        changed = {}
        best = json.loads((ROOT/"promotion/public-ods-rank-blend-75-25.json").read_text())
        for name,ref in (("lambdamart",public),("public_best",best)):
            f = ROOT/"full_graph"/ref["filename"]
            if sha(f)!=ref["downloaded_ods_sha256"]:
                raise ValueError(f"Changed public comparison {f}")
            baseline = winners(pl.read_parquet(f))
            assert top["feed_id"].equals(baseline["feed_id"])
            changed[name] = int((top["item_id"]!=baseline["item_id"]).sum())
        if dest.exists() and not pl.read_parquet(dest).equals(test):
            raise ValueError(f"Existing submission differs at {dest}")
        staged.replace(dest)
    report = dict(file=dest.name,sha256=sha(dest),parents=parents,weights=[.75,.25],validation=metrics,
                  paired_vs_lambdamart=comparison,bootstrap_draws=4096,rows=test.height,feeds=top.height,
                  template_order_verified=True,top1_changed=changed,public_ndcg=None)
    target = Path(__file__).with_name("gru-rank-blend-75-25.json")
    pending = target.with_suffix(".pending")
    pending.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    pending.replace(target)
    print(dest,report["sha256"],comparison,changed,flush=True)


if __name__=="__main__":
    run()
