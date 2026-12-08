"""Choose E125 weights using the early validation wave, then evaluate the fixed choice."""
import argparse
import json

import numpy as np
import torch
from avito_ranker.metrics import ndcg_per_feed

from .archive_model import ArchiveRanker
from .train import OUT, evaluation_split, score, temporal_split, write_array


def average(states):
    return {key: torch.stack([state[key] for state in states]).mean(0) if value.is_floating_point() else value
            for key,value in states[-1].items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early-epochs",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    parent=OUT.parent/"e125"
    models = [torch.load(parent/f"source-epoch{epoch}.pt",weights_only=True,map_location="cpu")
              for epoch in range(1,6)]
    arms={"final":models[-1],"swa345":average(models[2:])}
    if args.early_epochs:
        arms.update(ep1=models[0],ep2=models[1],swa12=average(models[:2]))
    val=evaluation_split("val",256)
    _,_,waves=temporal_split()
    kept=np.flatnonzero(waves["early"])
    meta={}
    net=ArchiveRanker().cuda()
    for name,state in arms.items():
        net.load_state_dict(state)
        p=score(net,val,kept)
        meta[name]=float(ndcg_per_feed(p,val.targets,val.candidate_offsets,val.feed_sizes)[kept].mean())
    chosen=max(meta,key=meta.get)
    dest=OUT.parent/("e125-checkpoints" if args.early_epochs else "e125-swa")
    dest.mkdir(exist_ok=True)
    (dest/"selection.json").write_text(json.dumps({"early":meta,"selected":chosen},indent=2))
    if chosen=="final":
        print(meta,chosen,flush=True)
        return
    net.load_state_dict(arms[chosen])
    torch.save(arms[chosen],dest/"selected.pt")
    val_scores=score(net,val)
    test_scores=score(net,evaluation_split("test",256))
    assert np.isfinite(val_scores).all() and np.isfinite(test_scores).all()
    after=ndcg_per_feed(val_scores,val.targets,val.candidate_offsets,val.feed_sizes)
    report={"selection":meta,"selected":chosen,"early":float(after[waves["early"]].mean()),
            "late":float(after[waves["late"]].mean()),"all":float(after.mean()),
            "comparison":"identical float32 score heads for all candidates"}
    write_array(dest/"source-val.npy",val_scores)
    write_array(dest/"source-test.npy",test_scores)
    (dest/"source-metrics.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
