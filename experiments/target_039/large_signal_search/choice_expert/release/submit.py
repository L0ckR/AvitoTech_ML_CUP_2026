"""Apply the frozen OOF-calibrated personal component of two experts to the current test ranking."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from evaluate import write_submission
from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.position_permutation.refit.gate120.submit import TEMPLATE
from ..evaluate import R02, centered, components
from .second import HERE, WORK, ARM

ROOT=HERE.parents[4]
KEYS=["feed_id","item_id"]
GATE=ROOT/"experiments/target_039/position_permutation/refit/gate120"
DOCUMENTED=ROOT/"experiments/neural_fulltrain_20261117/comparison-r02/results.json"
OUT=HERE/"submission-choice-personal-42-666.parquet"
SCHEMA={"feed_id":pl.Int32,"item_id":pl.Int32,"score":pl.Float32}
TESTS={k:WORK/f"test-predictions-{k}.parquet" for k in (42,666)}


def sources():
    recorded=json.loads((GATE/"public-result.json").read_text())
    current=ROOT/recorded["local_artifact"]
    assert digest(current)==recorded["local_sha256"]
    template_sha=json.loads((GATE/"submission.json").read_text())["template_sha256"]
    assert digest(TEMPLATE)==template_sha
    template=pl.read_parquet(TEMPLATE)
    assert template.schema==SCHEMA
    keys=template.select(KEYS).sort(KEYS)
    assert len(keys)==2904806 and keys["feed_id"].n_unique()==28595 and not keys.is_duplicated().any()
    feeds,items=(keys[k].to_numpy() for k in KEYS)
    base=pl.read_parquet(current).sort(KEYS)
    assert base.select(KEYS).equals(keys) and base["score"].is_finite().all()
    current_ranks=ordinal(feeds,items,base["score"].to_numpy())
    np.testing.assert_array_equal(base["score"].to_numpy(),current_ranks)
    known_hashes={x["path"]:x["sha256"] for x in json.loads(DOCUMENTED.read_text())["inputs"]}
    raw=[]; hashes={}
    for seed in (42,666,2026):
        path=R02/f"seed-{seed}/submission.parquet"
        hashes[str(seed)]=digest(path)
        assert hashes[str(seed)]==known_hashes[str(path)]
        frame=pl.read_parquet(path).sort(KEYS)
        assert frame.schema==SCHEMA and frame.select(KEYS).equals(keys)
        assert frame["score"].is_finite().all()
        raw.append(frame["score"].to_numpy().astype(float))
    raw=np.mean(raw,axis=0)
    starts,sizes=components(feeds)
    sorted_values=raw[np.lexsort((raw,feeds))]+1e-10*(np.arange(len(raw))-np.repeat(starts,sizes))
    anchor=np.empty(len(raw),float)
    anchor[np.lexsort((current_ranks,feeds))]=sorted_values
    assert np.array_equal(ordinal(feeds,items,anchor),current_ranks)
    audit=dict(rows=len(raw),feeds=len(sizes),public_ndcg=float(recorded["public_ndcg"]),template_sha256=template_sha,
               incumbent_sha256=digest(current),original_r02_test_sha256=hashes,zero_correction_replays_exact_ranks=True,
               max_feed=int(sizes.max()),test_scores_have_exact_template_keys=True)
    (HERE/"test-input-audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    return keys,anchor,starts,sizes,raw,current_ranks,audit


def build(paths,output):
    keys,anchor,st,sz,native,base,audit=sources()
    comparison=json.loads((HERE/"comparison.json").read_text())
    report=json.loads((HERE/"equal-42-666.json").read_text())
    assert comparison["release_supported"] and report["input_sha256"]==comparison["ensemble_sha256"]
    assert comparison["arm"]==ARM and comparison["weight_of_each_expert"]==.5
    assert all(report["waves"][w]["metrics"][ARM]["delta_ndcg"]>0 for w in ("early","late"))
    assert report["fit_feeds"]==7533 and report["fit_rows"]==726714
    params=report["weights"]["personal_vs_intrinsic"]
    expert={}
    hashes={}
    for seed,file in paths.items():
        x=pl.read_parquet(file).sort(KEYS)
        assert x.select(KEYS).cast(keys.schema).equals(keys) and all(x[k].is_finite().all() for k in ["direct","intrinsic"])
        expert[seed]={n:x[n].to_numpy().astype(float) for n in ("direct","intrinsic")}
        hashes[str(seed)]=digest(file)
    # Same float64 order of operations as second.main and the frozen calibration.
    sig=.5*(expert[42]["direct"]+expert[666]["direct"]) - .5*(expert[42]["intrinsic"]+expert[666]["intrinsic"])
    score=(params["base"]*centered(anchor,st,sz)+params["expert"]*(centered(sig,st,sz)/params["scale"])).astype(np.float32)
    assert np.isfinite(score).all()
    # Independent per-feed computation of scores from raw source logits, actual incumbent ranks and expert outputs.
    checked=np.empty_like(score)
    for left,n in zip(st,sz):
        sl=slice(left,left+n)
        sorted_native=np.sort(native[sl])+1e-10*np.arange(n)
        local_anchor=sorted_native[base[sl].astype(int)-1]
        checked[sl]=(params["base"]*(local_anchor-local_anchor.mean())+
                     params["expert"]*(sig[sl]-sig[sl].mean())/params["scale"]).astype(np.float32)
    np.testing.assert_allclose(checked,score,atol=5e-7,rtol=0)
    f,i=(keys[k].to_numpy() for k in KEYS)
    order=ordinal(f,i,score)
    np.testing.assert_array_equal(ordinal(f,i,checked),order)
    change=order!=base
    top=order==np.repeat(sz,sz)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage=Path(temp)/output.name
        write_submission(keys.with_columns(pl.Series("score",score)),TEMPLATE,stage)
        written=pl.read_parquet(stage)
        template=pl.read_parquet(TEMPLATE,columns=KEYS)
        assert written.schema==SCHEMA and written.select(KEYS).equals(template)
        np.testing.assert_array_equal(written.sort(KEYS)["score"].to_numpy(),score)
        if output.exists():
            assert digest(stage)==digest(output), "A different existing release cannot be overwritten"
        else:
            stage.replace(output)
    implicit_ties=sum(int(n-len(np.unique(score[l:l+n]))) for l,n in zip(st,sz))
    info={**audit,"inputs":hashes,"weights":params,"calibration_feeds":report["fit_feeds"],
          "output":str(output.resolve()),"sha256":digest(output),"bytes":output.stat().st_size,
          "changed_candidates":int(change.sum()),"changed_top1":int((change&top).sum()),
          "tied_candidate_surplus":implicit_ties,"template_order_and_float32_replay":"passed",
          "independent_per_feed_ranking_replay":"passed",
          "independent_max_raw_score_discrepancy":float(np.abs(checked-score).max()),
          "source_evaluator":report["evaluator_sha256"],"validation_ensemble_sha256":report["input_sha256"]}
    (HERE/"submission.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--audit-only",action="store_true")
    p.add_argument("--test-42",type=Path,default=TESTS[42])
    p.add_argument("--test-666",type=Path,default=TESTS[666])
    p.add_argument("--output",type=Path,default=OUT)
    args=p.parse_args()
    sources() if args.audit_only else build({42:args.test_42,666:args.test_666},args.output)
