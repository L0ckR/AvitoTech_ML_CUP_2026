"""Check cached host lookups against the encoder's native table builders on all split patterns."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data.flatten import SPLITS
from avito_ranker.features.trajectory_encoder import tables, train
from . import encoder_memory as memory
from . import hot_arrays


def check(tmp):
    rng = np.random.default_rng(20106)
    device = torch.device("cpu")
    base = tmp / "corpus"
    base.mkdir()
    vocab = 73
    lengths = np.array([0, 39, 12, 19, 0, 6, 87, 2, 18, 40, 1], np.int64)
    codes = np.array([2, 0, 2, 2, 0, 1, 2, 1, 2, 0, 1], np.int8)
    offsets = np.r_[0, lengths.cumsum()]
    ids = rng.integers(vocab, size=lengths.sum(), dtype=np.int32)
    next_fe = rng.integers(-1, vocab, size=len(ids), dtype=np.int32)
    next_fe[::4] = -1
    next_new = rng.integers(-1, vocab, size=len(ids), dtype=np.int32)
    next_new[::5] = -1
    values = dict(seq_off=offsets, seq_split=codes, tok_item=ids, tok_et=rng.integers(1,9,len(ids),dtype=np.int8),
                  tok_es=rng.integers(0,4,len(ids),dtype=np.int8), tok_cat=rng.integers(10,size=len(ids),dtype=np.int8),
                  tgt_fe=next_fe, tgt_new=next_new, tgt_fe_multi=np.tile(next_fe[:,None],(1,4)))
    for name, source in zip(("item_cnt","item_cnt_fe","item_cnt_new"), (ids,next_fe,next_new), strict=True):
        values[name] = np.bincount(source[source>=0],minlength=vocab).astype(np.int32)
    for name, data in values.items():
        np.save(base/(name+".npy"),data)
    mask = tmp/"mask.npy"
    content = tmp/"content.npy"
    np.save(mask,rng.random(vocab)>.2)
    np.save(content,rng.integers(-127,128,(vocab,128),dtype=np.int8))
    for split in SPLITS:
        directory = tmp/split
        directory.mkdir()
        np.save(directory/"cand_item_id.npy",rng.integers(vocab,size=120,dtype=np.int32))
        np.save(directory/"cand_category_id.npy",rng.integers(10,size=120,dtype=np.int8))

    with ExitStack() as stack:
        for module in (memory, tables, train):
            stack.enter_context(patch.object(module,"corpus_dir",lambda _c: base))
        for module in (memory,tables):
            stack.enter_context(patch.object(module,"content_files",lambda _v:(content,mask)))
        stack.enter_context(patch.object(memory,"root",lambda:tmp))
        stack.enter_context(patch.object(hot_arrays,"root",lambda:tmp))
        stack.enter_context(patch.object(memory.packed_targets,"root",lambda:tmp))
        stack.enter_context(patch.object(memory,"path",lambda _k:tmp))
        stack.enter_context(patch.object(tables,"read_flat",lambda s,k,**_kw: np.load(tmp/s/(k+".npy"))))
        for corpus in ("all","no_test","no_test"):
            native = tables.ItemTables(device,corpus,3,"partial")
            cached = memory.HostItems(device,corpus,3,"partial",resident=True,host_metadata=corpus=="no_test")
            def tensor(value):
                return torch.from_numpy(value.values) if isinstance(value,memory.HostArray) else value
            for key in ("has","slot","cat","corpus_items"):
                assert torch.equal(getattr(native,key),tensor(getattr(cached,key))), key
            np.testing.assert_array_equal(native.tab.numpy(),cached.tab.values)
            for key in ("count_fe","count_new"):
                np.testing.assert_array_equal(getattr(native,key),getattr(cached,key))
            native.set_sampling_correction(6144,2048,8192)
            cached.set_sampling_correction(6144,2048,8192)
            assert torch.equal(native.logq,tensor(cached.logq))
            cfg=dict(negatives_feed_open=32,negatives_new_item=16,negatives_uniform=64)
            sampled=[]
            for tableset in (native,cached):
                torch.manual_seed(52)
                sampled.append(train._negative_pool(torch.arange(11),torch.arange(8),tableset,cfg))
            assert torch.equal(*sampled)
            model=train.build_model(native.n_id,dict(d=48,layers=1,heads=6,dropout=.05),dict(d_id=16,id_bias=True))
            trial=torch.tensor([[2,5,-1],[0,8,12]],device=device)
            results=[]
            for tableset in (native,cached):
                torch.manual_seed(99)
                results.append(tableset.rep(model,trial,valid=trial>=0,id_drop=.3))
            assert torch.equal(*results)
            original = train.CorpusOnGpu(device,corpus,4)
            alternative = memory.HostCorpus(device,corpus,4)
            for head, array in original.start_tgt.items():
                assert torch.equal(array,alternative.start_tgt[head])
            for h in ("fe","new"):
                np.testing.assert_array_equal(original.tgt[h].numpy(),alternative.tgt[h].values)
            for key in ("item","et","es","feed_opens"):
                np.testing.assert_array_equal(getattr(original,key).numpy(),getattr(alternative,key).values)

    n = 1_000_013
    shared = dict(count_fe=rng.integers(10_000,size=n,dtype=np.int32),
                  count_new=rng.integers(10_000,size=n,dtype=np.int32), n_items=n,
                  tab=SimpleNamespace(device=device),corpus_items=np.arange(n,dtype=np.int32))
    original, cached = SimpleNamespace(**shared),SimpleNamespace(**shared)
    cached.place=torch.from_numpy
    tables.ItemTables.set_sampling_correction(original,6144,2048,8192)
    memory.HostItems.set_sampling_correction(cached,6144,2048,8192)
    assert torch.equal(original.logq,cached.logq)
    return dict(sequences=len(lengths),events=len(ids),splits=list(SPLITS),vocabulary=vocab,
                exact_logq_items=n,bit_equal=True,test_exclusion=True,cached_reload=True)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        result = check(Path(folder))
    Path(__file__).with_name("encoder-lookup-check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)
