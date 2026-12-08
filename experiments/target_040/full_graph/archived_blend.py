"""Evaluate the fixed half-rank blend with the historical adapted r02 ensemble."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import blend_rank_predictions, write_submission
from neural_prepare import write_json
from .. import validation
from ..swing.measure import ndcg, offsets
from . import pool


ARCHIVED = Path("solution/history-neural-fulltrain-r02")
TEST_SHA = "d3839fb9d655535c729795747b31629105a008d184b42ee70ab695d791a191d5"


def run(args):
    model = args.models/f"trees-{args.step}"
    selected = model/"selected-val.parquet"
    stream = json.loads((model/"analysis.json").read_text())
    old_val, old_test = [ARCHIVED/k for k in ("ensemble-validation.parquet", "submission-ensemble.parquet")]
    if pool.digest(selected) != stream["val_sha"] or pool.digest(old_test) != TEST_SHA:
        raise ValueError("Archived ensemble or tree validation lineage mismatch")
    if args.action == "test":
        path = model/"selected-test.parquet"
        check = json.loads(path.with_suffix(".json").read_text())
        fit = json.loads(args.report.read_text())
        if (check["matching_validation_sha"] != stream["val_sha"] or check["sha256"] != pool.digest(path)
                or fit["tree_val_sha"] != stream["val_sha"] or pool.digest(old_val) != fit["archive_val_sha"]):
            raise ValueError("The requested test blend differs from validation")
        blended = blend_rank_predictions(pl.read_parquet(old_test), pl.read_parquet(path), .5)
        out = model/"submission-archived-half.parquet"
        tmp = out.with_suffix(".partial")
        write_submission(blended, args.raw/"sample_submission.parquet", tmp)
        tmp.replace(out)
        write_json(out.with_suffix(".json"), dict(sha256=pool.digest(out), validation_report_sha=pool.digest(args.report)))
        return
    raw = validation.read_labels(args.raw).filter(pl.col("timestamp") > validation.FIT_END)
    historical = pl.read_parquet(old_val)
    frame = validation.align(raw, historical).rename({"score":"old"})
    incoming = pl.read_parquet(selected).join(frame.select(pool.KEYS), on=pool.KEYS, how="semi")
    frame = frame.join(incoming.rename({"score":"new"}), on=pool.KEYS, how="left", validate="1:1", maintain_order="left")
    blend = blend_rank_predictions(historical, incoming, .5)
    frame = frame.join(blend.rename({"score":"half"}), on=pool.KEYS, how="left", validate="1:1", maintain_order="left")
    feeds = pl.read_parquet(sorted((args.raw/"val/impressions").glob("part-*.parquet")), columns=["feed_id","user_id"])
    frame = frame.join(feeds, on="feed_id", how="left", validate="m:1", maintain_order="left")
    if frame.null_count().to_numpy().any():
        raise ValueError("Missing held-out scores")
    f, t, y, u = [frame[k].to_numpy() for k in ("feed_id", "timestamp", "target", "user_id")]
    starts, _ = offsets(f)
    values = {k:ndcg(f, y, frame[k].to_numpy()) for k in ("old", "new", "half")}
    values["issued_swa512"] = pl.DataFrame({"feed_id":f[starts]}).join(
        pl.read_parquet(validation.ARCHIVE, columns=["feed_id","issued_swa512"]), on="feed_id", how="left",
        validate="1:1", maintain_order="left")["issued_swa512"].to_numpy()
    campaign = json.loads((ARCHIVED/"campaign.json").read_text())
    waves = {}
    for wave, use in (("early", t[starts] <= validation.TUNE_END), ("late", t[starts] > validation.TUNE_END)):
        vals = {k:a[use] for k,a in values.items()}
        scores = {k:float(a.mean()) for k,a in vals.items()}
        ref = campaign["ensemble"]["tuning" if wave == "early" else wave]["ndcg"]
        if (int(use.sum()) != validation.EXPECTED[wave][0] or abs(ref - scores["old"]) > 1e-12
                or not all(np.isfinite(a).all() for a in vals.values())):
            raise ValueError("Historical held-out receipt differs")
        waves[wave] = dict(feeds=int(use.sum()), ndcg=scores, paired={
            "half_minus_"+k:pool.pair(vals["half"], vals[k], u[starts][use], f[starts][use])
            for k in ("old", "new", "issued_swa512")})
    write_json(args.report, dict(waves=waves, tree_val_sha=stream["val_sha"], archive_val_sha=pool.digest(old_val),
                                  archive_test_sha=TEST_SHA, tree_step=args.step, weight=.5,
                                  historical_selection=campaign["selection"]))
    print({w:v["ndcg"] for w,v in waves.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "test"))
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--models", type=Path, default=Path(".cache/target040/reference-inputs"))
    p.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    args = p.parse_args()
    args.report = Path(__file__).with_name(f"archived-blend-{args.step}.json")
    run(args)
