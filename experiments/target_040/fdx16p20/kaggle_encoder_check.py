"""Replay two Kaggle optimizer deltas across an epoch and compare every weight and the RNG."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.features.trajectory_encoder import files, train
from . import encoder_memory as memory
from .encoder_resume import resumable
from .encoder_resume_check import Interruptible, Interrupted, MiniCorpus, MiniItems
from .compact_content import IndexedContent
from .kaggle_encoder import DeltaSnapshots, KaggleItems, SegmentSaved, checkpoint_chain, extend_chain, write_record
from .kaggle_cold import ColdSnapshots, restore_weights
from .kaggle_encoder_specs import fingerprint
from .storage import digest


def check(folder, device, cold=False):
    recipe = tomllib.loads(files.recipe_file().read_text())
    recipe["model"].update(d=48,layers=1,heads=6)
    recipe["variants"]["id128_bias"]["d_id"] = 8
    recipe["training"].update(epochs=3,max_positions=32,negatives_feed_open=12,negatives_new_item=4,negatives_uniform=8)
    def run(state=None):
        with ExitStack() as stack:
            stack.enter_context(memory.offloaded(folder/"moments"))
            stack.enter_context(patch.object(train,"ItemTables",MiniItems))
            stack.enter_context(patch.object(train,"CorpusOnGpu",MiniCorpus))
            if state is not None:
                stack.enter_context(resumable(state))
            model = train.fit_encoder("all","id128_bias",recipe,device,lambda _:None)
            rng = torch.cuda.get_rng_state(device) if device.type=="cuda" else torch.get_rng_state()
            return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, rng
    expected, rng = run()
    mounted = folder/"inputs"
    base = mounted/"base"
    base.mkdir(parents=True)
    ident = dict(model="fixture")
    if cold:
        anchor = base/"fdx-seed.json"
        n_rows = MiniItems(torch.device("cpu")).n_id+1
        write_record(anchor,dict(step=0,identity=ident,logical_steps=12,sparse=fingerprint(n_rows,"id128_bias",recipe)))
    else:
        original = folder/"original"
        try:
            run(Interruptible(original,3))
        except Interrupted:
            pass
        (base/"current.json").symlink_to(original/"current.json")
        sha = digest(base/"current.json")
        write_record(base/"fdx-checkpoint.json",dict(pointer_sha256=sha))
        for file in (original/"step-3").iterdir():
            (base/file.name).symlink_to(file)
    steps = []
    for segment, length in ((1,2),(2,3),(3,0)):
        scratch = folder/f"scratch-{segment}"
        scratch.mkdir()
        chain = extend_chain(mounted,anchor,segment) if cold else checkpoint_chain(mounted,scratch,sha,segment)
        out = folder/f"output-{segment}"
        out.mkdir()
        snapshots = ColdSnapshots if cold else DeltaSnapshots
        state = snapshots(out/"optimizer-delta",ident,chain,segment,float("inf"),length,
                          staging=scratch/"staging" if segment!=2 else None)
        try:
            values, actual_rng = run(state)
        except SegmentSaved:
            assert length > 0
            receipt = json.loads((state.folder/"fdx-delta.json").read_text())
            steps.append(receipt["step"])
            # Bind-mounted notebook outputs appear as ordinary directories to Path.rglob.
            out.rename(mounted/f"part-{segment}")
    assert steps == ([2,5] if cold else [5,8]) and torch.equal(rng, actual_rng)
    if cold:
        out.rename(mounted/f"part-{segment}")
        chain = extend_chain(mounted,anchor,segment+1)
        torch.manual_seed(recipe["training"]["seed"])
        model = train.build_model(n_rows-1,recipe["model"],recipe["variants"]["id128_bias"])
        rebuilt = restore_weights(model,chain)
        for k,v in rebuilt.state_dict().items():
            if not torch.equal(v,values[k]):
                raise ValueError(f"Scoring reconstruction changed trained tensor {k}")
    error = max((v-values[k]).abs().max().item() for k,v in expected.items())
    if error > 2e-6:
        raise ValueError(f"Segment continuation differs on {device}: {error}")
    return dict(delta_steps=steps, final_step=12, parameters=len(expected),max_error=error,rng_equal=True,
                restored_for_scoring=cold)


def check_item_tables():
    rng = np.random.default_rng(82)
    primary = torch.device("cuda:0")
    peer = torch.device("cuda:1") if torch.cuda.device_count()>=2 else torch.device("cpu")
    table = rng.integers(-127,128,(9,128),dtype=np.int8)
    index = rng.integers(0,9,32,dtype=np.int32)
    has,cat,slot,logq = index>0,index.astype(np.int8)%5,np.arange(32,dtype=np.int32),rng.normal(size=32).astype(np.float32)
    items = object.__new__(KaggleItems)
    items.tab = memory.HostArray(IndexedContent(table,index),primary)
    items.has,items.cat,items.slot,items.logq = [memory.HostArray(a,primary) for a in (has,cat,slot,logq)]
    items.peer,items.cached_pool = peer,None
    items.peer_tables = [torch.from_numpy(a).to(peer) for a in (table,index,has,cat,slot,logq)]
    ids = torch.tensor([[-1,0,4],[31,4,17]],device=primary)
    expected = memory.HostItems.select(items,ids,correction=True)
    actual = items.select(ids,correction=True,cache_pool=True)
    assert all(torch.equal(a,b) for a,b in zip(expected,actual,strict=True))
    assert items.select(ids,correction=True,cache_pool=True) is actual
    items.corpus_items=memory.HostArray(np.arange(32,dtype=np.int32),primary)
    with patch.object(torch.cuda,"mem_get_info",return_value=(12<<30,16<<30)):
        items.use_device_metadata()
    assert all(torch.equal(a,b) for a,b in zip(expected,items.select(ids.clone(),correction=True),strict=True))
    assert torch.equal(items.corpus_items,torch.arange(32,device=primary,dtype=torch.int32))
    return dict(source=str(peer),training_device=str(primary),fields=len(actual),bit_equal=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = {}
    with TemporaryDirectory() as temp:
        for kind in ("cpu","cuda"):
            folder = Path(temp)/kind
            folder.mkdir()
            results[kind] = check(folder,torch.device(kind))
    results["item_lookup"] = check_item_tables()
    write_record(Path(__file__).with_name("kaggle-delta-check.json"),results)
    print(results,flush=True)
