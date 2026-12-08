"""Record actual training/fold overlap and prediction ancestry for every ballot."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from .library import WORK, ROOT, HERE, PROD, OOF, SID, DATA, TREE, CHOICE, PUB, sha


def main():
    strong=json.loads((HERE.parent/"cross_source_stack/strong.json").read_text())
    assert sha(TREE/"strong-val.parquet")==strong["sha256"]
    folds=pl.read_parquet(OOF/"folds.parquet")
    pack=np.load(DATA)
    off=pack["off"][:-1]
    feeds=pack["f"][off]
    t=pack["t"][off]
    sub={}
    for name in ("fit","cal"):
        rows=folds.filter(pl.col("feed_id").is_in(feeds[pack[name]].tolist()))
        future=concurrent=0
        for fold in rows["fold"].unique():
            training=folds.filter(pl.col("fold")!=fold)
            cases=rows.filter(pl.col("fold")==fold)
            assert not set(training["user_group"]).intersection(cases["user_group"])
            future+=int((cases["timestamp"]<training["timestamp"].max()).sum())
            concurrent+=int((cases["timestamp"]==training["timestamp"].max()).sum())
        sub[name]={"rows":rows.height,"OOF_rows_with_later_training_feed":future,"OOF_rows_with_same_training_max_timestamp":concurrent}
    pfiles=[DATA,OOF/"folds.parquet",TREE/"strong-val.parquet",CHOICE/"validation-predictions-equal-42-666.parquet",PUB,
            ROOT/"solution/sid-next-item-20261118/submission-sid-next-r02.parquet"]
    for seed in (42,666,2026):
        pfiles.extend([OOF/f"oof_nn_seed-{seed}.parquet",PROD/f"seed-{seed}/model.pt",PROD/f"seed-{seed}/pretrained.pt",
                       PROD/f"seed-{seed}/validation_predictions.parquet",PROD/f"seed-{seed}/submission.parquet"])
        if seed !=2026:
            pfiles.extend([SID/f"seed-{seed}/warm.pt",SID/f"seed-{seed}/model.pt",
                           CHOICE/f"expert-{seed}.pt",CHOICE/f"test-predictions-{seed}.parquet"])
    pfiles.extend([Path(strong["boost"]["full512"]["checkpoint"]),Path(strong["hstu"]["hstu"]["checkpoint"])])
    document={"fold_audit":sub,"periods":{k:{"feeds":int(pack[k].sum()),"first_timestamp":int(t[pack[k]].min()),
                  "last_timestamp":int(t[pack[k]].max())} for k in ("fit","cal","early","late")},
              "excluded_feeds":int(len(t)-sum(pack[k].sum() for k in ("fit","cal","early","late"))),
              "production_source_buyer_overlap":strong["source_buyer_overlap"],
              "r02_selected_epoch":{str(s):json.loads((PROD/f"seed-{s}/run.json").read_text())["selected_epoch"] for s in (42,666,2026)},
              "sid_selected_epoch":{str(s):json.loads((SID/f"seed-{s}/run.json").read_text())["selected_epoch"] for s in (42,666)},
              "input_sha256":{str(p):sha(p) for p in pfiles},"additional_test_in_order":{}}
    test_times=np.concatenate([np.load(p) for p in sorted(Path("/tmp/avito-sequential-transducer/test").glob("*/timestamp.npy"))])
    document["test_dates"]={"first":int(test_times.min()),"last":int(test_times.max()),"feeds":len(test_times),"strictly_after_all_val":bool(test_times.min()>t.max())}
    assert document["test_dates"]["strictly_after_all_val"]
    for name in ("sid-warm","catboost","hstu","r02_source"):
        path=WORK/f"{name}-test.parquet"
        if path.exists():document["additional_test_in_order"][str(path)]=sha(path)
    (HERE/"provenance.json").write_text(json.dumps(document,indent=2)+"\n")
    print(sub,flush=True)


if __name__=="__main__":main()
