"""Compare three independently trained, equally weighted source rankers with the two-seed pool."""
import argparse
import hashlib
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import polars as pl

from . import against_swa, check
from ... import evaluate as ev
from ...grouped_adaptation.swa_source import profiles
from ...history_pretrain.evaluate import paired
from ...transfer_audit.chronological import calibration_data
from ...weight_average import after_fullft, evaluate as averages


def members(split, step):
    keys, off, graph, _, _ = profiles(split)
    native, proof = against_swa.source(step, split, keys)
    pair = averages.raw_model(graph, "mean", "pool", off)
    total = sum(ev.standardized(graph[k], off) for k in ("mean42", "mean666"))
    def add_member(value):
        return ((total + ev.standardized(value, off)) / 3.).astype("f4")
    pools = {"pair":pair, "trio":add_member(native), "native":native}
    if split == "val":
        rng = np.random.default_rng(check.SEED)
        permuted = native.copy()
        digest = hashlib.sha256()
        for lo, hi in zip(off[:-1], off[1:], strict=True):
            order = rng.permutation(hi-lo)
            permuted[lo:hi] = native[lo+order]
            digest.update(order.astype("<i4").tobytes())
        if digest.hexdigest() != check.PERMUTATION_SHA:
            raise ValueError("Native score shuffle differs from the matched overlay")
        pools["shuffle"] = add_member(permuted)
    return keys, off, pools, proof


def evaluate_scores(scores, keys, y, judge):
    feed, item = (keys[k].to_numpy() for k in ev.KEY)
    results = {k:ev.assess(a, feed, item, y, judge) for k,a in scores.items()}
    return dict(ndcg={k:v["summary"]["ndcg"] for k,v in results.items()},
                versus_pair=paired(results["trio"], results["pair"], y),
                versus_shuffle=paired(results["trio"], results["shuffle"], y))


def validate(step):
    keys, off, pools, proof = members("val", step)
    with np.load(ev.DATA) as archive:
        d = dict(archive)
    judge = ev.official_scorer()
    source = evaluate_scores(pools, keys, d["y"], judge)
    card, _ = against_swa.issued()
    behavior = ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    calibration, yc, oc, parent = calibration_data()
    waves = {}
    for w in ("cal","early","late"):
        keep = np.repeat(d[w], np.diff(off))
        subkeys = keys.filter(pl.Series(keep))
        y = d["y"][keep]
        sizes = np.diff(off)[d[w]]
        offsets = np.r_[0, sizes.cumsum()]
        if w == "cal":
            if not subkeys.cast(calibration.schema).equals(calibration):
                raise ValueError("Calibration has different slot coordinates")
            np.testing.assert_array_equal(y, yc)
            np.testing.assert_array_equal(offsets, oc)
            anchor = parent["chronological_refit"]
        else:
            anchor = behavior[keep]
        scores = {k:after_fullft.half(anchor, pools[k][keep], offsets) for k in ("pair","trio","shuffle")}
        waves[w] = evaluate_scores(scores, subkeys, y, judge)
        expected = .3744081237623924 if w=="cal" else card["waves"][w]["ndcg"]["mean"]
        np.testing.assert_allclose(waves[w]["ndcg"]["pair"], expected, atol=1e-12, rtol=0)
    eligible = source["versus_pair"]["delta"]>0 and all(v[k]["delta"]>0 for v in waves.values()
                                                        for k in ("versus_pair","versus_shuffle"))
    out = dict(step=step, source_all=source, waves=waves, eligible=eligible, native=proof,
               graph_reference=against_swa.ISSUED, protocol_sha=ev.sha(check.HERE/"member_pool.md"), public=None)
    ev.write_report(check.HERE/f"members-{step}.json", out)
    print("Three-member source", step, source["ndcg"], {w:v["versus_pair"]["delta"] for w,v in waves.items()},
          "eligible", eligible, flush=True)
    return out


def release(step, result):
    keys, _, pools, proof = members("test", step)
    if not result["eligible"] or result["native"]["ckpt_sha"] != proof["ckpt_sha"]:
        raise ValueError("Mismatched native member in the test release")
    with TemporaryDirectory(dir=check.RUN) as tmp:
        path=Path(tmp)/"source.parquet"
        keys.with_columns(pl.Series("score",pools["trio"])).write_parquet(path)
        receipt=ev.build_test(path,check.HERE/f"submission-member-pool-{step}.parquet",.5)
    ev.write_report(check.HERE/f"members-{step}-test.json",dict(**receipt,native=proof,
                    validation_sha=ev.sha(check.HERE/f"members-{step}.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",type=int,choices=check.STEPS)
    validate(parser.parse_args().step)
