"""Verify the frozen graph-source window 481..512 without running the ranker."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from . import collect, stream
from .. import evaluate as ev, train
from ..collab_input import continue_graph as graph, graph_pool, pair


def stamp(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def config(card, seed, split):
    if isinstance(card,(str,Path)):
        card=json.loads(Path(card).read_text())
    cfg=card["config"]
    if (cfg["split"]!=split or cfg["window_end"]!=512 or f"mean{seed}" not in cfg["models"] or
            cfg["device"]!="cpu" or cfg["dtype"]!="bf16" or cfg["microbatch"]!=64):
        raise ValueError(f"Unexpected {split} inference configuration for mean{seed}/512")
    return cfg["sources"][str(seed)]


def check(seed, validation_manifest, test_manifest):
    seed=int(seed)
    if seed not in (42,666) or stream.WIDTH!=32 or 512 not in stream.ENDS:
        raise ValueError("Expected a 32-state graph window ending at 512")
    joined, window_sha=stream.read(stream.bundle(seed,512))
    milestone, milestone_sha=stream.read(graph.job_for(seed)/"512.pt")
    anchor_dir=train.WORK/"graph-epoch-states"
    frozen, frozen_sha=stream.read(anchor_dir/f"start-{seed}-512.pt")
    anchor_card=json.loads((anchor_dir/"sources-512.json").read_text())[str(seed)]
    sources=joined["sources"]
    if (len(sources)!=32 or len(set(sources))!=32 or any(not re.fullmatch("[0-9a-f]{64}",s) for s in sources) or
            sources!=config(validation_manifest,seed,"val") or sources!=config(test_manifest,seed,"test") or
            frozen_sha!=sources[-1] or anchor_card!={"sha256":frozen_sha,"index":512,"steps":joined["steps"]}):
        raise ValueError("Frozen source digests differ across the inference manifests, bundle or terminal optimizer archive")
    plan=graph.schedule()
    graph_info,_=graph_pool.member(seed,512,plan)
    if (graph_info["milestone_sha"]!=milestone_sha or milestone["recipe"]!=joined["recipe"] or
            frozen["recipe"]!=joined["recipe"] or frozen["records"]!=milestone["records"] or
            not all(s["index"]==512 and s["steps"]==24791 for s in (joined,frozen,milestone)) or
            not sum(len(opt["state"]) for opt in frozen["opts"])):
        raise ValueError("Optimizer archive, milestone or graph training recipe differs")
    excluded=pair.excluded_buyers()
    records=milestone["records"][-32:]
    if len(records)!=32:
        raise ValueError("Missing graph window records")
    for idx,r in enumerate(records,481):
        part=int(plan[idx-1])
        shard=train.Shard("train",part)
        eligible=~np.isin(shard.uid,excluded)
        if (r["index"]!=idx or r["part"]!=part or r["visits"]!=int(eligible.sum()) or
                r["candidates"]!=int(shard.size[eligible].sum())):
            raise ValueError(f"Native train exposure differs at {seed}/{idx}")
    with torch.random.fork_rng(devices=[]):
        model=graph.expand_model(train.new_model())
    if model.config.to_dict()!=joined["recipe"]["model_config"]:
        raise ValueError("Model architecture differs from original graph source")
    params=set(dict(model.named_parameters()))
    names=set(model.state_dict())
    weights=(joined["last"],milestone["model"],frozen["model"],joined["mean"])
    if any(set(w)!=names for w in weights):
        raise ValueError("Different state tensor names")
    changed=0
    mean_digest=hashlib.sha256()
    for k in sorted(names):
        a,b,c,m=(w[k] for w in weights)
        if (a.shape!=m.shape or a.dtype!=m.dtype or a.dtype!=b.dtype or a.dtype!=c.dtype or
                not torch.equal(a,b) or not torch.equal(a,c) or not torch.isfinite(m).all()):
            raise ValueError(f"Last state or mean tensor layout differs for {k}")
        if not torch.equal(a,m):
            if k not in params:
                raise ValueError(f"Unexpected changed normalization buffer {k}")
            changed+=1
        mean_digest.update(json.dumps([k,str(m.dtype),list(m.shape)],separators=(",",":")).encode())
        mean_digest.update(m.contiguous().numpy().tobytes())
    if not changed:
        raise ValueError("Averaged parameters equal the single last endpoint throughout")
    return dict(seed=seed,first_index=481,last_index=512,optimizer_step=joined["steps"],source_count=32,
                bundle_sha=window_sha,mean_tensor_state_sha=mean_digest.hexdigest(),
                milestone_sha=milestone_sha,raw_optimizer_snapshot_512_sha=frozen_sha,
                origin_64_sha=graph_info["source_at_64_sha"],ordered_sources_sha=stamp(sources),
                recipe_sha=stamp(joined["recipe"]),native_records_sha=stamp(records),
                named_tensors=len(names),changed_mean_parameters=changed,constant_buffers=len(names-params),
                window_feeds=sum(r["visits"] for r in records),window_candidates=sum(r["candidates"] for r in records),
                validation_and_test_source_lists_match=True,terminal_tensors_equal=True,
                mean_recomputed_from_all_raw_states=False,unavailable_raw_optimizer_snapshots="481..511",
                terminal_raw_payload_verified=True)
