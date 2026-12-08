"""Train the native FDX history block to forecast previous feed opens within their category."""
import numpy as np
import torch
from torch.nn import functional as F

from ..history_joint.objective import HistoryObjective
from . import pseudo_tune, student

OUT = student.DEST/"causal-next-event"
ARMS = ("next_event", "permuted_next_event")


class SequenceAuxiliary:
    def __init__(self,data,device,arm):
        self.data = data
        self.permute = arm == ARMS[1]
        self.rng = torch.Generator().manual_seed(student.SEED + 1441)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(student.SEED + 1442)
            self.head = torch.nn.Linear(192,128).to(device)
        self.counts = {"valid":0,"slates":0,"alternatives":0}

    def draw(self,b):
        # The newest event is at index zero. Token t+1 only has access to older events.
        take = b.history_mask[:,1:] & b.history_has_embedding[:,1:] & b.history_has_embedding[:,:-1]
        take &= (b.history_event_type[:,:-1] == 1) & (b.history_event_source[:,:-1] == 1)
        offsets = self.data.history_offset[b.feed_index,None]
        slots = torch.arange(b.history_mask.shape[1])
        emb = self.data.history_embedding_row[(offsets+slots).clamp_max(self.data.n_history-1)]
        take &= emb[:,:-1] != emb[:,1:]
        if not take.any():
            return None
        random = torch.rand(take.shape,generator=self.rng).masked_fill(~take,-1)
        ix = random.topk(min(24,take.shape[1]),dim=1).indices
        row = torch.arange(len(ix))[:,None].expand_as(ix)
        keep = take.gather(1,ix)
        row,ix = row[keep],ix[keep]
        keys = torch.as_tensor(np.asarray(self.data.user_ids[b.feed_index.numpy()],dtype="i8"))
        keys = torch.where(keys>0,keys,-1-b.feed_index)[row]
        cat,item = b.history_category[row,ix],emb[row,ix]
        different = (keys[:,None]!=keys[None,:]) & (item[:,None]!=item[None,:])
        negatives = different & (cat[:,None]==cat[None,:])
        keep = negatives.any(1)
        if not keep.any():
            return None
        noise = torch.rand(negatives.shape,generator=self.rng).masked_fill(~negatives,-1)
        wrong = noise.argmax(1)
        target = wrong if self.permute else torch.arange(len(row))
        menu = negatives | torch.eye(len(row),dtype=torch.bool)
        self.counts["valid"] += int(keep.sum())
        self.counts["slates"] += int(torch.unique(row[keep]).numel())
        self.counts["alternatives"] += int(negatives[keep].sum())
        return b,row,ix,menu,target,keep

    def backward(self,model,draw,device):
        b,*cpu = draw
        # The click pass has already copied the same batch to the device.
        b=student.memory_batch(b,device)
        row,ix,menu,target,keep=(x.to(device) for x in cpu)
        with torch.autocast(device.type,dtype=torch.bfloat16):
            tokens=HistoryObjective.causal_tokens(model,b)
            q=F.normalize(self.head(tokens[row,ix+1]).float(),dim=-1)
            raw=q @ b.history_unit[row,ix].detach().T
        logits=(raw.float()/.08).masked_fill(~menu,-1e4)
        loss=F.cross_entropy(logits,target,reduction="none") * keep
        per=torch.zeros(len(b.feed_index),device=device).scatter_add_(0,row,keep.float())
        (.10*(loss/per[row].clamp_min(1)).sum()/student.BATCH).backward()

    def state(self):
        return {"head":self.head.state_dict(),"draw":self.rng.get_state(),"counts":self.counts}

    def restore(self,state):
        self.head.load_state_dict(state["head"])
        self.rng.set_state(state["draw"])
        self.counts=state["counts"]


def check():
    from dataclasses import replace
    import json
    from avito_ranker.data.flatten import read_feeds
    from avito_ranker.model import Ranker
    from avito_ranker.model.config import RankerConfig
    from avito_ranker.model.inputs import InputView
    from ..dec05_history_choice.evaluate import NATIVE, RICH
    from ..fdx_pilot.large_subset import compact_subset

    torch.set_num_threads(2)
    ids=np.load(NATIVE/"distilled/source-fidx.npy")[::103][:64]
    data=compact_subset(read_feeds("train"),ids,InputView(()),"cpu",256,scattered=True)
    state=torch.load(RICH/"exam-adapted/source.pt",map_location="cpu",mmap=True,weights_only=True)
    model=Ranker(RankerConfig.from_dict(state["config"])).eval()
    model.load_state_dict(state["model"])
    batch=data.gather(np.arange(16))
    arms=[SequenceAuxiliary(data,torch.device("cpu"),a) for a in ARMS]
    draws=[a.draw(batch) for a in arms]
    if arms[0].counts!=arms[1].counts or arms[0].counts["valid"]==0:
        raise ValueError("Unmatched sampled choices")
    np.testing.assert_array_equal(draws[0][3],draws[1][3])
    if not (draws[0][-2][draws[0][-1]]!=draws[1][-2][draws[1][-1]]).all():
        raise ValueError("Random control shares a true target")
    arms[0].backward(model,draws[0],torch.device("cpu"))
    grad=float(model.history_content.weight.grad.abs().sum())
    if not grad>0 or not np.isfinite(grad):
        raise ValueError("No learning signal in shared history encoder")
    with torch.no_grad():
        orig=HistoryObjective.causal_tokens(model,batch)
        x=batch.history_unit.clone()
        x[:,0]=torch.flip(x[:,0],dims=[1])
        mod=HistoryObjective.causal_tokens(model,replace(batch,history_unit=x))
        err=(orig[:,1:]-mod[:,1:]).abs().max().item()
        if err>1e-5:
            raise ValueError("Auxiliary scores depend on a future history item")
    receipt=dict(draws=arms[0].counts,gradient_l1=grad,future_change_max=err)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"causality.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    if parser.parse_args().check:
        check()
    else:
        pseudo_tune.main(OUT,ARMS,sequence=True)
