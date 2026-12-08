"""Causality, target permutation and transfer checks for next-item SID pretraining."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import polars as pl
import torch

from pretrain import (COLUMNS, READ_WIDTH, NextSIDRanker, build_corpus, chunk_examples,
                      paired_donors, pretrain_sid)
from sid_data import load_assets
from sid_model import SIDRanker

ROOT = Path(__file__).resolve().parents[2]
RAW = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
WARM = Path("/tmp/avito-fulltrain/sid-results/sid-pilot/runs/semantic/warm.pt")


class ProtocolChecks(unittest.TestCase):
    def test_future_and_permutation(self):
        rng = np.random.default_rng(31)
        books = [rng.normal(size=(64,128)).astype(np.float32) * .01 for _ in range(2)]
        vectors = rng.integers(-127, 128, size=(50,128), dtype=np.int8)
        size = READ_WIDTH
        items = np.arange(1,size+1)
        frame = pl.DataFrame({"user_id":[4], "timestamp":[1670000000], "feed_id":[25],
                              COLUMNS[0]:[items.tolist()], COLUMNS[1]:[items.tolist()],
                              COLUMNS[2]:[[7]*size]})
        original = chunk_examples(frame,vectors,books)
        changed = frame.with_columns(pl.Series(COLUMNS[1], [[34,35,36,37] + items.tolist()[4:]]))
        revised = chunk_examples(changed,vectors,books)
        np.testing.assert_array_equal(original["context"][original["cut"]>=4],revised["context"][revised["cut"]>=4])
        for i, cut in enumerate(original["cut"]):
            np.testing.assert_array_equal(original["context_item"][i], items[cut+1:cut+9])
        repeated = items.copy()
        repeated[2] = repeated[0]
        changed = chunk_examples(frame.with_columns(pl.Series(COLUMNS[0],[repeated.tolist()])), vectors, books)
        self.assertNotIn(0, changed["cut"])

        users = np.repeat(np.arange(1,151),4)
        ids = rng.integers(1,30,len(users))
        hist = rng.integers(1,30,(len(users),8))
        data = {"user":users, "target_item":ids,"context_item":hist,"category":users%4,"day":users%3}
        train = users%6 != 0
        fit, donor = paired_donors(data,train)
        np.testing.assert_array_equal(np.sort(fit), np.sort(donor))
        self.assertTrue(np.all(users[fit] != users[donor]))
        self.assertTrue(np.all(train[fit] & train[donor]))
        self.assertTrue(np.all(data["category"][fit] == data["category"][donor]))
        self.assertTrue(np.all(data["day"][fit] == data["day"][donor]))
        self.assertFalse((ids[donor,None] == hist[fit]).any())
        self.assertGreater(len(fit), .90*train.sum())

    def test_zero_gain_and_neutral_missing(self):
        kwargs = dict(feature_count=2,history_limit=12,width=16,layers=1,dropout=0.)
        old = SIDRanker(**kwargs).eval()
        model = NextSIDRanker(**kwargs).eval()
        model.load_sid_state_dict(old.state_dict())
        n=4
        batch = {"candidate_embeddings":torch.randn(1,n,128), "candidate_features":torch.randn(1,n,2),
                 "candidate_category":torch.ones(1,n,dtype=torch.long),"candidate_padding":torch.zeros(1,n,dtype=torch.bool),
                 "user_embedding":torch.randn(1,128), "candidate_sid":torch.randint(0,64,(1,n,2))}
        for hist in (0,3):
            batch.update(history_embeddings=torch.randn(1,hist,128),history_sid=torch.randint(0,64,(1,hist,2)),
                         history_category=torch.ones(1,hist,dtype=torch.long),history_type=torch.ones(1,hist,dtype=torch.long),
                         history_source=torch.ones(1,hist,dtype=torch.long),history_padding=torch.zeros(1,hist,dtype=torch.bool))
            self.assertTrue(torch.equal(old(batch),model(batch)))
            with torch.no_grad():
                model.sid_gain.fill_(1.)
            batch["history_sid"].fill_(-1)
            self.assertTrue(torch.equal(old(batch),model(batch)))
            with torch.no_grad():
                model.sid_gain.zero_()

    @unittest.skipUnless(RAW.is_dir() and WARM.is_file(), "Local training shard and pilot warm checkpoint required")
    def test_real_corpus_and_updates(self):
        files = sorted((RAW/"impressions").glob("*.parquet"))[:1]
        assets = load_assets(ROOT/"experiments/sid_pilot_20261118/sid_assets.npz")
        ck = torch.load(WARM, map_location="cpu", weights_only=True)
        base = NextSIDRanker(**ck["model_params"])
        base.load_sid_state_dict(ck["state_dict"])
        with TemporaryDirectory() as d:
            manifest = build_corpus(RAW,assets,d,files=files)
            self.assertEqual(build_corpus(RAW,assets,d,files=files),manifest)
            records = []
            for arm in ("true", "shuffle"):
                model = copy.deepcopy(base)
                rec = pretrain_sid(model, d, arm, device="cpu", epochs=1, batch_size=512)
                records.append(rec)
                for k,v in base.state_dict().items():
                    if k in ("category.first_sid.weight", "category.full_sid.weight"):
                        self.assertFalse(torch.equal(v,model.state_dict()[k]))
                        self.assertTrue(torch.equal(v[0],model.state_dict()[k][0]))
                    else:
                        self.assertTrue(torch.equal(v,model.state_dict()[k]))
            for k in ("steps","examples","order_sha256","corpus_sha256","initial_target_bits"):
                self.assertEqual(records[0][k],records[1][k])
            print("Real-data auxiliary smoke", records, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
