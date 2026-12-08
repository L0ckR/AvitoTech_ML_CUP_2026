"""CPU smoke of real test inference, template order, and every release predicate."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from . import pair, release
from .. import evaluate as ev
from .. import train
from .adapter import CollabInput


def gate_check():
    checks=("real_vs_zero","blend_real_vs_parent","blend_real_vs_blend_zero")
    waves={w:{"paired":{c:{"delta":.1} for c in checks}} for w in ("early","late")}
    d=dict(shared_weight=.25,waves=waves)
    assert release.eligible(d)
    for w in waves:
        for c in checks:
            waves[w]["paired"][c]["delta"]=0.
            assert not release.eligible(d)
            waves[w]["paired"][c]["delta"]=.1
    d["shared_weight"]=0.
    assert not release.eligible(d)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    gate_check()
    _, models, _ = pair.initial("cpu")
    model = models["real"].eval()
    args=SimpleNamespace(microbatch=64,device="cpu")
    bank=train.vectors("test")
    frames=pair.forecast_shard({"real":model},args,"test",0,bank,np.random.default_rng(99))
    shard,block,lut=train.prepare("test",0,bank,"cpu")
    ids=next(iter(train.batches(shard,np.arange(len(shard)),args.microbatch,np.random.default_rng(99),False)))
    direct = CollabInput(block).convert(ids,lut)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        # Dense inputs are computed in FP32, as in the normal forecast.
        with torch.autocast("cpu",enabled=False):
            dense = model.dense_features(direct)
        ref=model(direct,dense)[direct.candidate_mask].float().numpy()
    actual=frames["real"]
    keys=pl.DataFrame(dict(feed_id=np.repeat(shard.feed,shard.size),item_id=shard.iid))
    assert actual.select(ev.KEY).equals(keys) and actual["score"].is_finite().all()
    rows=np.concatenate([np.arange(shard.offset[j],shard.offset[j+1]) for j in ids])
    diff=float(np.max(abs(ref-actual["score"].to_numpy()[rows])))
    assert diff==0., diff
    receipt=json.loads((ev.kernel.HERE/"submission.json").read_text())
    parent=ev.kernel.HERE/receipt["file"]
    with TemporaryDirectory() as directory:
        dst=Path(directory)/"identity-template.parquet"
        made=ev.build_test(parent,dst,1.)
        got=pl.read_parquet(dst)
        template=pl.read_parquet(ev.TEMPLATE)
        parent_frame=pl.read_parquet(parent)
        assert got.schema==template.schema and got.select(ev.KEY).equals(template.select(ev.KEY))
        np.testing.assert_array_equal(got["score"].to_numpy().view("u4"),parent_frame["score"].to_numpy().view("u4"))
    out=dict(device="cpu", carries_real_pair_branch=True, reference_model="expanded source, without pair updates",
             test_shard=0,rows=len(actual),feeds=len(shard),direct_rows=len(ref),
             max_abs_to_independent_direct_forward=diff, accepted_only_all_positive_comparisons=True,
             complete_template_rows=made["rows"],complete_template_feeds=made["feeds"],
             official_template_sha256=made["sample_sha256"],full_template_order_schema_and_identity_scores_exact=True)
    ev.write_report(pair.HERE/"release-smoke.json",out)
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    main()
