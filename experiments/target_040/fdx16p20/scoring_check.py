"""Compare all six released candidate scores with host-side item and ID lookups."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from avito_ranker.features.trajectory_encoder import files, score, train
from avito_ranker.features.trajectory_encoder.tables import ItemTables
from . import encoder_memory as memory
from .encoder import FeedChunk


def run(device):
    rng=np.random.default_rng(39)
    torch.manual_seed(889)
    codes=rng.integers(-127,128,size=(1024,128),dtype=np.int8)
    native=SimpleNamespace(tab=torch.as_tensor(codes,device=device),slot=torch.arange(1024,device=device)%203,
                           has=torch.rand(1024,device=device)>.1,cat=torch.arange(1024,device=device)%8)
    native.rep=ItemTables.rep.__get__(native)
    host=SimpleNamespace(**vars(native))
    host.tab=memory.HostArray(codes,device)
    host.rep=ItemTables.rep.__get__(host)
    original=train.build_model(202,dict(d=48,layers=1,heads=6,dropout=.05),dict(d_id=12,id_bias=True))
    local=memory.move_model(deepcopy(original),device,copy_ids=True)
    original=original.to(device)
    lengths=np.array([0,1,32,0,4,37])
    m=np.array([4,20,18,9,5,32])
    hist=dict(item_id=rng.integers(len(codes),size=lengths.sum(),dtype=np.int32),
              event_type=rng.integers(1,9,size=lengths.sum(),dtype=np.int8),
              event_source=rng.integers(0,4,size=lengths.sum(),dtype=np.int8))
    c=rng.integers(len(codes),size=m.sum(),dtype=np.int32)
    expected=score.score_chunk(original,native,score.FeedChunk(device,lengths,hist,m,c))
    actual=score.score_chunk(local,host,FeedChunk(device,lengths,hist,m,c))
    for k in files.SCORE_KEYS:
        np.testing.assert_array_equal(expected[k],actual[k])
    empty={k:v[:0] for k,v in hist.items()}
    empty_result=score.score_chunk(local,host,FeedChunk(device,np.zeros(len(m),np.int64),empty,m,c))
    for k in ("hmax32","hmax8","idmax32"):
        np.testing.assert_array_equal(empty_result[k],np.full(m.sum(),-2,np.float32))
    assert all(np.isfinite(a).all() for a in empty_result.values())
    return dict(feeds=len(m),candidates=int(m.sum()),scores=list(files.SCORE_KEYS),host_lookup_exact=True,
                empty_histories_finite=True,empty_similarities=-2,device=str(device))


if __name__=="__main__":
    torch.set_num_threads(2)
    proof=run(torch.device("cpu"))
    Path(__file__).with_name("scoring-check.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(proof,flush=True)
