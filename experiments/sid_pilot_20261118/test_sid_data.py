"""CPU checks for joint hash matching, split-local vectors, feed alignment and padding."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"research/semantic_ids_20261118")]
from neural_data import FeedData
from quantize import TRAIN, encode, load_vectors
from sid_data import Assets, codes_for, load_assets, sid_collate, wrap_sid_data


class TestSidecar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_assets(HERE/"sid_assets.npz")

    def test_irregular_lengths_missing_and_zero_padding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"impressions").mkdir()
            entries = [
                dict(feed_id=11,timestamp=102,user_id=22,item_id=[10],idx=[1],cat=[2],hid=[],hix=[],hc=[]),
                dict(feed_id=12,timestamp=101,user_id=23,item_id=[11,0,13],idx=[1,2,-1],cat=[2,3,4],
                     hid=[10,0,15],hix=[1,2,1],hc=[2,3,2])]
            rows = []
            for e in entries:
                ids = e["item_id"]
                row = {k:e[k] for k in ["feed_id","timestamp","user_id","item_id"]}
                row.update(category_id=e["cat"],item_id__embedding_idx=e["idx"],user_embedding=[1]*128,
                           history__item_id=e["hid"],history__item_id__embedding_idx=e["hix"],history__category_id=e["hc"],
                           history__event_source=[1]*len(e["hid"]),history__event_type=[2]*len(e["hid"]))
                row.update({f"f{i}":[.1*i]*len(ids) for i in range(1,6)})
                rows.append(row)
            raw = pl.DataFrame(rows)
            file = root/"impressions/part.parquet"
            raw.write_parquet(file)
            raw_vectors = np.random.default_rng(22).integers(-4,5,(3,128),dtype=np.int8)
            raw_vectors.tofile(root/"data.memmap")
            (root/"data.meta").write_text(json.dumps({"dtype":"int8","shape":[3,128]}))
            data = FeedData(root,history_limit=2)
            for arm in ["random","semantic"]:
                result = wrap_sid_data(data,arm,self.assets,[file])
                a,b = result[0],result[-1]
                self.assertEqual(a["candidate_sid"].dtype,torch.long)
                self.assertEqual(a["history_sid"].shape,(2,2))
                self.assertTrue((a["candidate_sid"][1:]==-1).all())
                self.assertTrue((a["history_sid"][1]==-1).all())
                self.assertTrue((a["history_sid"][0]>=0).all())
                torch.testing.assert_close(a["history_sid"][0],b["candidate_sid"][0])
                packed = sid_collate([a,b])
                for prefix in ["history","candidate"]:
                    self.assertTrue((packed[f"{prefix}_sid"][packed[f"{prefix}_padding"]] == -1).all())
                self.assertTrue((sid_collate([b])["history_sid"]).shape==(1,0,2))
                np.testing.assert_array_equal(result[0]["candidate_features"],data[0]["candidate_features"])
                if arm == "semantic":
                    np.testing.assert_array_equal(a["candidate_sid"][0],encode(raw_vectors[1:2],self.assets.books)[0])
            wrong = root/"wrong.parquet"
            raw.with_columns(pl.col("item_id").list.reverse()).write_parquet(wrong)
            with self.assertRaisesRegex(ValueError,"order"):
                wrap_sid_data(data,"hash",self.assets,[wrong])
            # The production occurrence key includes pos even if item IDs repeat.
            prod=root/"prod.parquet"
            repeated=raw.with_columns(pl.Series("item_id",[[10],[11,11,13]]))
            repeated.with_columns(pl.Series("pos",[[0],[2,3,4]])).write_parquet(prod)
            po=FeedData(root,files=[prod],history_limit=2)
            w=wrap_sid_data(po,"random",self.assets,[prod])
            self.assertEqual(w[0]["position"].tolist(),[2,3,4])
            repeated.with_columns(pl.Series("pos",[[0],[3,2,4]])).write_parquet(wrong)
            with self.assertRaisesRegex(ValueError,"order"):
                wrap_sid_data(po,"random",self.assets,[wrong])

    def test_hash_matches_joint_distribution_and_fallback(self):
        count = np.zeros((129,4096),dtype=np.uint32)
        count[2,0],count[2,65],count[3,130]=30000,70000,70000
        count[-1]=count[:-1].sum(axis=0)
        assets = Assets(self.assets.books,count.cumsum(axis=1,dtype=np.uint32),123)
        n=100000
        ids=np.arange(1,n+1)
        v=np.ones((n,128),dtype=np.int8)
        h=codes_for(v,ids,np.full(n,2),"hash",assets)
        self.assertTrue(np.array_equal(h[:,0],h[:,1]))
        self.assertLess(abs((h[:,0]==0).mean()-.30),.006)
        h=codes_for(v,ids,np.full(n,127),"hash",assets)
        self.assertTrue(set(np.unique(h[:,0]))=={0,1,2})
        self.assertLess(abs((h[:,0]==2).mean()-7/17),.006)
        v[1].fill(0)
        check=codes_for(v[:3],[0,22,23],[3,3,3],"hash",assets)
        np.testing.assert_array_equal(check,[[-1,-1],[-1,-1],[2,2]])


def real_checks():
    assets = load_assets(HERE/"sid_assets.npz")
    val = Path("/tmp/avito-model-plan/real_val")
    cols = ["item_id","category_id","item_id__embedding_idx"]
    def source(root):
        file=sorted((root/"impressions").glob("*.parquet"))[0]
        frame=pl.read_parquet(file,columns=cols)
        return (frame.explode(cols).filter((pl.col("item_id")>0)&(pl.col(cols[-1])>=0))
                .unique("item_id",keep="first").sort("item_id"))
    pairs=source(TRAIN).join(source(val),on="item_id",suffix="_val").sort("item_id").head(4096)
    ids=pairs["item_id"].to_numpy()
    tr=load_vectors(TRAIN)[pairs[cols[-1]].to_numpy()]
    va=load_vectors(val)[pairs[cols[-1]+"_val"].to_numpy()]
    cats=pairs["category_id"].to_numpy()
    val_cats=pairs["category_id_val"].to_numpy()
    valid=tr.any(1)&va.any(1)&(cats==val_cats)
    assert valid.sum()>0
    hash_t=codes_for(tr[valid],ids[valid],cats[valid],"hash",assets)
    hash_v=codes_for(va[valid],ids[valid],val_cats[valid],"random",assets)
    np.testing.assert_array_equal(hash_t,hash_v)
    reclassified=tr.any(1)&va.any(1)&(cats!=val_cats)
    h1=codes_for(tr[reclassified],ids[reclassified],cats[reclassified],"random",assets)
    h2=codes_for(va[reclassified],ids[reclassified],val_cats[reclassified],"random",assets)
    file=sorted((val/"impressions").glob("*.parquet"))[0]
    original=FeedData(val,files=[file],history_limit=256,limit=15)
    semantic=wrap_sid_data(original,"semantic",assets,[file])
    placebo=wrap_sid_data(original,"hash",assets,[file])
    valid_candidate=(semantic.candidate_sid[:,0]>=0)
    valid_history=(semantic.history_sid[:,0]>=0)
    torch.testing.assert_close(valid_candidate,placebo.candidate_sid[:,0]>=0)
    torch.testing.assert_close(valid_history,placebo.history_sid[:,0]>=0)
    return {"test":"pass","hash_stability_key":"(item_id, category_id) for nonmissing vectors",
            "shared_items_examined":len(pairs),"shared_valid_same_category_matching_hash":int(valid.sum()),
            "shared_items_with_category_disagreement":int((cats!=val_cats).sum()),
            "shared_reclassified_with_changed_control_code":int((h1!=h2).any(1).sum()),
            "shared_items_with_different_raw_vectors":int(np.any(tr[valid]!=va[valid],axis=1).sum()),
            "real_wrapped_feeds":len(original),"real_candidates":len(valid_candidate),"real_history_events":len(valid_history),
            "real_missing_candidates":int((~valid_candidate).sum()),"real_missing_history_events":int((~valid_history).sum())}


if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestSidecar)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if "--real" in sys.argv:
        report=real_checks()
        print(json.dumps(report))
        if "--save" in sys.argv:
            (HERE/"sid-data-checks.json").write_text(json.dumps(report,indent=2)+"\n")
