"""CPU arithmetic, frozen calibration, differing seed lineage, and full template verification."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

from . import continue_graph as cg, graph_pool as gp, pair
from .. import evaluate as ev


def columns(path, keys):
    return ev.keyed_scores(path,keys)


def exact_sample(raw,scores,offsets):
    ids=np.random.default_rng(775).choice(len(offsets)-1,150,replace=False)
    max_error=0.
    for f in ids:
        sl=slice(offsets[f],offsets[f+1])
        values=[x[sl].astype("f8") for x in raw.values()]
        z=[(x-x.mean())/(x.std() if x.std()>0 else 1.) for x in values]
        expected=((z[0]+z[1])/2).astype("f4")
        max_error=max(max_error,float(np.max(abs(expected-scores[sl]))))
    assert max_error<1e-6
    return max_error


def main():
    plan=cg.schedule()
    anchor,sig=gp.member(42,80,plan)
    assert anchor["milestone_sha"]==cg.PAIRED_SHA and sig["training_horizon"][-1][2]==3875
    real,proof=gp.forecast(anchor,"source","val",SimpleNamespace(device="cpu"))
    assert real==pair.WORK/"real-val.parquet" and ev.sha(real)==proof["forecast_sha"]
    raw_report=json.loads((pair.HERE/"paired-results.json").read_text())
    modified=raw_report["training"]
    modified[-1]["steps"]+=1
    try:
        gp.verify_rows(modified,plan,80)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong graph optimization step was accepted")
    out={"purpose":"Arithmetic and data plumbing only. Second input is a control forecast, not graph seed 666.",
         "actual_seed42_anchor_sha":anchor["milestone_sha"],"anchor_real_val_sha":proof["forecast_sha"],
         "tampered_step_rejected":True,"seed_weights":[.5,.5]}
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        val=root/"pool-val.parquet"
        keys,offsets,scores,values=gp.pool_files({42:real,666:pair.WORK/"zero-val.parquet"},"val",val)
        out["val_candidate_keys"]=len(keys)
        out["sampled_val_max_abs"]=exact_sample(values,scores,offsets)
        frozen=gp.freeze(val,{"smoke":True},root/"lock.json")
        assert gp.freeze(val,{"smoke":True},root/"lock.json")==frozen
        report=ev.score_validation(val)
        assert report["selected_weight"]==frozen["selected_weight"]
        out["frozen_calibration_weight_reproduced_by_all_waves"]=True
        out["calibration_feeds"]=frozen["cal_feeds"]
        receipt=json.loads((ev.kernel.HERE/"submission.json").read_text())
        parent=ev.kernel.HERE/receipt["file"]
        prior=ev.kernel.HERE.parent/"exact_covisits"/"recent"/receipt["parent_file"]
        assert ev.sha(prior)==receipt["parent_sha256"]
        test=root/"pool-test.parquet"
        tk,to,ts,tv=gp.pool_files({42:parent,666:prior},"test",test)
        out["sampled_test_max_abs"]=exact_sample(tv,ts,to)
        temp_result=root/"result.parquet"
        release=ev.build_test(test,temp_result,frozen["selected_weight"])
        template=pl.read_parquet(ev.TEMPLATE)
        got=pl.read_parquet(temp_result)
        assert got.schema==template.schema and got.select(ev.KEY).equals(template.select(ev.KEY))
        pred=ev.mixture(tv[42],ts,ev.standardized(tv[42],to),ev.standardized(ts,to),frozen["selected_weight"])
        np.testing.assert_array_equal(columns(temp_result,tk).view("u4"),pred.view("u4"))
        out.update(test_rows=release["rows"],test_feeds=release["feeds"],verified_submission_scores_bitwise=True,
                   template_sha=release["sample_sha256"])
    ev.write_report(pair.HERE/"graph-pool-smoke.json",out)
    print(out,flush=True)


if __name__=="__main__":
    main()
