"""Validate SID ranker compatibility, gradient flow, code mapping, and reload."""

import argparse
import io
import json
from pathlib import Path
import sys
import unittest

import torch

from neural_model import HistoryRanker
from sid_model import SIDRanker, _TokenCategories


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def toy_batch():
    rng = torch.Generator().manual_seed(204)
    feeds, candidates, history, dim = 2, 4, 3, 8
    return {
        "user_embedding": torch.randn(feeds, dim, generator=rng),
        "candidate_embeddings": torch.randn(feeds, candidates, dim, generator=rng),
        "candidate_features": torch.randn(feeds, candidates, 3, generator=rng),
        "candidate_category": torch.randint(1, 6, (feeds, candidates), generator=rng),
        "candidate_padding": torch.tensor([[False, False, False, False],[False,False,True,True]]),
        "history_embeddings": torch.randn(feeds, history, dim, generator=rng),
        "history_category": torch.randint(1,6,(feeds,history),generator=rng),
        "history_type": torch.randint(1,6,(feeds,history),generator=rng),
        "history_source": torch.randint(1,6,(feeds,history),generator=rng),
        "history_padding": torch.tensor([[False,False,False],[True,True,True]]),
        "candidate_sid": torch.tensor([[[0,0],[1,0],[2,5],[-1,-1]],[[0,0],[1,1],[2,2],[0,1]]]),
        "history_sid": torch.tensor([[[3,63],[4,0],[-1,-1]],[[1,1],[1,1],[1,1]]]),
    }


class SIDModelTests(unittest.TestCase):
    def setUp(self):
        self.params=dict(feature_count=3, embedding_dim=8, width=16,layers=1,dropout=.2,history_limit=6)

    def test_rng_and_zero_start(self):
        torch.manual_seed(987)
        plain=HistoryRanker(**self.params)
        expected=torch.get_rng_state().clone()
        torch.manual_seed(987)
        sid=SIDRanker(**self.params)
        self.assertTrue(torch.equal(torch.get_rng_state(),expected))
        state=sid.state_dict()
        for k,w in plain.state_dict().items():
            self.assertTrue(torch.equal(w,state[k]),k)
        extras=set(state)-set(plain.state_dict())
        self.assertEqual(extras,{"category.first_sid.weight","category.full_sid.weight"})
        self.assertTrue(all(torch.count_nonzero(state[k])==0 for k in extras))
        batch=toy_batch()
        with torch.no_grad():
            self.assertTrue(torch.equal(plain.eval()(batch),sid.eval()(batch)))
        self.assertIsInstance(batch["candidate_category"],torch.Tensor)

    def test_tied_trainable_gradient_padding_and_reload(self):
        model=SIDRanker(**self.params).eval()
        batch=toy_batch()
        score=model(batch)
        (score*torch.tensor([[1.,2.,3.,4.],[2.,3.,4.,5.]])).sum().backward()
        a,b=model.category.first_sid,model.category.full_sid
        for gradient in (a.weight.grad,b.weight.grad):
            self.assertEqual(float(gradient[0].abs().sum()),0.)
        # First code 3 and pair (3,63) appear in an unpadded history only.
        for table,rows in [(a,[1,4]),(b,[1,3*64+63+1])]:
            for i in rows:
                self.assertGreater(float(table.weight.grad[i].abs().sum()),0.)
        with torch.no_grad():
            a.weight.add_(.01*a.weight.grad)
            b.weight.add_(.01*b.weight.grad)
        with torch.no_grad():
            altered=model(batch)
        self.assertFalse(torch.equal(altered,score))
        stream=io.BytesIO()
        torch.save(model.state_dict(),stream)
        stream.seek(0)
        restored=SIDRanker(**self.params).eval()
        restored.load_state_dict(torch.load(stream,map_location="cpu",weights_only=True),strict=True)
        with torch.no_grad():
            self.assertTrue(torch.equal(altered,restored(batch)))
        with self.assertRaises(ValueError):
            restored.load_baseline_state_dict(model.state_dict())
        invalid_state=dict(HistoryRanker(**self.params).state_dict())
        invalid_state.pop("item.weight")
        with self.assertRaises(RuntimeError):
            restored.load_baseline_state_dict(invalid_state)

    def test_offsets_missing_padding_and_empty_history(self):
        model=SIDRanker(**self.params).eval()
        layer=model.category
        with torch.no_grad():
            layer.first_sid.weight[3].fill_(2)
            layer.full_sid.weight[2*64+4+1].fill_(5)
        cat=torch.tensor([[1,1,1,1,1,1,1]])
        sid=torch.tensor([[[2,4],[2,2],[2,-1],[-1,4],[-1,-1],[2,4],[63,63]]])
        pad=torch.tensor([[False,False,False,False,False,True,False]])
        baseline=layer(cat)
        actual=layer(_TokenCategories(cat,sid,pad))
        expect=torch.tensor([[7.,2.,2.,0.,0.,0.,0.]])
        torch.testing.assert_close(actual,baseline+expect[...,None])
        with self.assertRaises(IndexError):
            layer(_TokenCategories(cat,torch.full_like(sid,64),pad))
        batch=toy_batch()
        for k in batch:
            if k.startswith("history_"):
                batch[k]=batch[k][:,:0]
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model(batch)).all())


def real_parity():
    import numpy as np
    import polars as pl
    from neural_data import FeedData,collate_feeds
    sys.path.insert(0,str(ROOT/"research/semantic_ids_20261118"))
    from quantize import encode

    original=ROOT/"solution/history-neural-fulltrain-r02/seed-666/pretrained.pt"
    ck=torch.load(original,map_location="cpu",weights_only=True)
    data_root=Path("/tmp/avito-ml-cup-2026/neural-raw/train")
    source=sorted((data_root/"impressions").glob("*.parquet"))[0]
    features=Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/train")/source.name
    ids=(pl.read_parquet(source,columns=["feed_id","timestamp"]).sort("timestamp","feed_id").head(4)["feed_id"].to_list())
    numeric=pl.scan_parquet(features).filter(pl.col("feed_id").is_in(ids)).collect()
    data=FeedData(data_root,history_limit=ck["model_params"]["history_limit"],
                  features=numeric,feature_names=ck["feature_names"],prior_table=ROOT/"solution/item_priors.parquet",
                  limit=4,files=[source])
    data.set_normalization(ck["normalization"])
    batch=collate_feeds([data[i] for i in range(4)])
    with np.load(ROOT/"research/semantic_ids_20261118/codebooks.npz") as data_book:
        books=(data_book["first"],data_book["second"])
    for prefix in ("candidate","history"):
        vectors=batch[prefix+"_embeddings"]
        ids=encode(vectors.reshape(-1,vectors.shape[-1]).numpy(),books)
        batch[prefix+"_sid"]=torch.from_numpy(ids.astype(np.int64)).reshape(*vectors.shape[:2],2)
    plain=HistoryRanker(**ck["model_params"]).eval()
    model=SIDRanker(**ck["model_params"]).eval()
    plain.load_state_dict(ck["state_dict"])
    model.load_baseline_state_dict(ck["state_dict"])
    with torch.no_grad():
        scores=plain(batch)
        after=model(batch)
    if not torch.equal(scores,after):
        raise AssertionError("The zero-SID warm start changed anchor logits")
    return {"checkpoint":str(original.relative_to(ROOT)),"train_shard":source.name,
            "feeds":4,"scored_candidates":int((~batch["candidate_padding"]).sum()),"nonpadding_history_tokens":int((~batch["history_padding"]).sum()),
            "bitwise_equal_fp32_logits":True,"max_abs_logit_delta":float((scores-after).abs().max()),
            "additional_parameters":sum(p.numel() for p in model.parameters())-sum(p.numel() for p in plain.parameters())}


if __name__=="__main__":
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser()
    parser.add_argument("--real-output",type=Path)
    args=parser.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(SIDModelTests)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.real_output:
        result=real_parity()
        args.real_output.write_text(json.dumps(result,indent=2)+"\n")
        print(result)
