"""Compare packed GRU histories and full-view inputs with direct per-feed computation."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from avito_ranker.model import Ranker

from neural_prepare import write_json
from ..reference_inputs.blocks import order
from .context_blocks import CONTEXT, CONTEXT_COLS, GRAPH_COLS
from .light_member import FullData
from .train import BoundModel, make_model


def run():
    torch.set_num_threads(2)
    data = FullData(SimpleNamespace(device="cpu", view="gru"))
    src = data.sources["train"]
    idx = int(order(len(src.n), "train")[0])
    block = data.load_block("train", idx)
    s = block.s
    ids = np.unique(np.r_[np.argsort(s.hlen, kind="stable")[::95][:18],
                          np.flatnonzero(s.hlen == 0)[:2], np.argmax(s.hlen)])
    batch = block.gather(ids)
    from experiments.target_039.large_signal_search.retrieved_history_ranker import inputs
    from ..reference_inputs import sequence
    plain = inputs.convert(block.block, ids, block.bank, block.probability)
    mask = batch.candidate_mask
    rows = batch.candidate_row[mask].numpy()
    with np.load(src.cache(idx), allow_pickle=False) as saved:
        x = saved["features"][rows]
    seq = np.load(sequence.OUT/"train"/f"{idx:04d}.npy", mmap_mode="r")[rows]
    oracle = np.column_stack([x[:, GRAPH_COLS], x[:, CONTEXT_COLS], np.log1p(seq)]).clip(-10,10).astype("f2")
    np.testing.assert_array_equal(batch.inputs[mask].numpy()[:, -len(GRAPH_COLS)-len(CONTEXT):], oracle)
    model = data.model_factory(128, 1531, "cpu").eval()
    base = BoundModel(model, block.context)
    dense = base.dense_features(plain)
    torch.testing.assert_close(model.dense_features(batch), dense, rtol=0, atol=0)
    with torch.no_grad():
        actual, valid = model._context(batch)
        raw, expected_mask = Ranker._context(model, batch)
        torch.testing.assert_close(valid, expected_mask)
        torch.testing.assert_close(actual[:, 0], raw[:, 0], rtol=0, atol=0)
        largest = 0.
        for i, length in enumerate(s.hlen[ids]):
            if length == 0:
                continue
            h = raw[i:i+1, 1:int(length)+1]
            independent, _ = model.gru(h.contiguous())
            reference = model.gru_norm(h+independent)
            packed = actual[i:i+1, 1:int(length)+1]
            torch.testing.assert_close(packed, reference, rtol=2e-5, atol=2e-6)
            largest = max(largest,float((reference-packed).abs().max()))
        changed = replace(batch, history_unit=batch.history_unit.masked_fill(~batch.history_mask[..., None], .23))
        other, _ = model._context(changed)
        torch.testing.assert_close(actual[valid], other[valid], rtol=0, atol=0)
        torch.testing.assert_close(base(plain,dense),model(batch,dense),rtol=0,atol=0)
    model.train()
    scores, position = base(plain,dense,with_position_scores=True)
    (scores[mask].mean()+position[mask].mean()).backward()
    both = [float(p.grad.norm()) for p in (model.gru.weight_ih_l0,model.gru.weight_ih_l0_reverse)]
    assert all(np.isfinite(both)) and min(both)>0
    record = dict(train_block=idx, feeds=len(ids), candidates=int(mask.sum()), min_history=int(s.hlen[ids].min()),
                  max_history=int(s.hlen[ids].max()), input_features=dense.shape[-1], source_features_equal=True,
                  packed_vs_independent_max_abs=largest, padding_invariant=True, neural_logits_equal=True,
                  forward_reverse_gradient_norms=both, trainable_parameters=sum(p.numel() for p in model.parameters()))
    write_json(Path(__file__).with_name("recurrent-check.json"),record)
    print(record)


def warm_start(step,relative_activity=False):
    from . import pool
    from ..reference_inputs import prior_audience

    torch.set_num_threads(2)
    checkpoint = Path(f".cache/target040/graph192-601/mean-{step}.pt")
    data = FullData(SimpleNamespace(device="cpu", view="typed", graph_init=checkpoint,relative_activity=relative_activity))
    src = data.sources["train"]
    idx = int(order(len(src.n), "train")[0])
    block = data.load_block("train",idx)
    ids = np.arange(64)
    batch = block.gather(ids)
    model = data.model_factory(192, 1537, "cpu").eval()
    graph = make_model(192,601,"cpu").eval()
    graph.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
    data.initialize(model)
    n = graph.config.view.n_inputs
    old = replace(batch, inputs=batch.inputs[..., :n])
    narrow, wide = graph.dense_features(old), model.dense_features(batch)
    torch.testing.assert_close(wide[..., :narrow.shape[-1]], narrow, rtol=0, atol=0)
    extra = len(prior_audience.NAMES) + len(CONTEXT) + 2*len(model.config.view.ranked)
    assert wide.shape[-1] == narrow.shape[-1]+extra
    assert torch.count_nonzero(model.dense_mlp[0].weight[:, -extra:]) == 0
    assert torch.count_nonzero(model.wide.weight[:, -extra:]) == 0
    mask = batch.candidate_mask
    with torch.no_grad():
        a = graph(old,narrow)[mask]
        b = model(batch,wide)[mask]
    torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
    record = dict(step=step,source_sha=pool.digest(checkpoint),old_columns=narrow.shape[-1],new_columns=wide.shape[-1],
                  source_columns_exact=True, added_weights_zero=True, feeds=len(ids), candidates=int(mask.sum()),
                  max_initial_logit_difference=float((a-b).abs().max()),audience_receipt=data.audience_receipt)
    if relative_activity:
        from scipy.stats import rankdata
        ref_columns = []
        for r,j in enumerate(model.config.view.ranked):
            for g,size in enumerate(batch.feed_size.tolist()):
                raw=batch.inputs[g,:size,j].numpy()
                rank=(rankdata(raw,method="average")-1)/max(1,size-1)
                z=(raw-raw.mean())/(raw.std()+1e-4)
                np.testing.assert_allclose(wide[g,:size,-4+2*r].numpy(),rank,atol=1e-7,rtol=0)
                np.testing.assert_allclose(wide[g,:size,-3+2*r].numpy(),z,atol=2e-6,rtol=2e-6)
            ref_columns.append(model.config.view.columns[j].file)
        record["relative_columns_checked"]=ref_columns
    suffix = "-relative" if relative_activity else ""
    write_json(Path(__file__).with_name(f"warm-start-{step}{suffix}.json"),record)
    print(record)


@torch.inference_mode()
def adaptation_inputs(checkpoint):
    import json
    from avito_ranker.model import build_ranker
    from . import finetune, pool
    from .light_member import LightData

    cfg = json.loads((checkpoint.parent/"config.json").read_text())
    args = SimpleNamespace(source=checkpoint.parent,step=int(checkpoint.stem.split("-")[-1]),device="cpu",
            raw=Path(".cache/target040/raw/competition"),items=Path(".cache/target040/item-response/items.parquet"),
            r02_dir=Path(".cache/target040/graph-pool"),view="typed" if "audience_sha" in cfg else "light",
            mask_audience=cfg.get("mask_audience",False))
    torch.set_num_threads(2)
    trained = (FullData(args) if args.view == "typed" else LightData(args)).load_block("val",0)
    evaluation = finetune.EvaluationSplit("val",args)
    width = len(evaluation.extra_names)
    evaluation.apply_scaler(np.zeros(width,"f4"),np.ones(width,"f4"))
    ids = np.unique(np.r_[np.argsort(trained.s.hlen,kind="stable")[::57],np.argmax(trained.s.size)])
    which = {int(fid):i for i,fid in enumerate(evaluation.slates.feed)}
    native = np.array([which[int(fid)] for fid in trained.s.feed[ids]])
    first,actual = trained.gather(ids),evaluation.gather(native)
    np.testing.assert_array_equal(trained.s.iid[first.candidate_row[first.candidate_mask].numpy()],
                                  evaluation.slates.iid[actual.candidate_row[actual.candidate_mask].numpy()])
    torch.testing.assert_close(first.inputs,actual.inputs,atol=0,rtol=0)
    model = build_ranker(finetune.source(args)[0]).eval()
    ref = model(first,model.dense_features(first))
    tested = model(actual,model.dense_features(actual))
    mask = first.candidate_mask
    torch.testing.assert_close(ref[mask],tested[mask],atol=3e-6,rtol=2e-6)
    proof = dict(checkpoint=str(checkpoint),sha256=pool.digest(checkpoint),feeds=len(ids),candidates=int(mask.sum()),
                 source_features_equal=True,max_logit_error=float((ref[mask]-tested[mask]).abs().max()))
    write_json(Path(__file__).with_name("adapter-check-"+args.view+".json"),proof)
    print(proof)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm-start", type=int)
    parser.add_argument("--relative-activity",action="store_true")
    parser.add_argument("--adapter",type=Path)
    args = parser.parse_args()
    if args.adapter:
        adaptation_inputs(args.adapter)
    elif args.warm_start is not None:
        warm_start(args.warm_start,args.relative_activity)
    else:
        run()
