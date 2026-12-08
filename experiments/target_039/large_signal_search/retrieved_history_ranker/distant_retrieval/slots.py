"""Change only the neighbour selection statement of the pinned retrieval component."""
import hashlib
import inspect
import textwrap
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import torch

from .. import inputs
from avito_ranker.model.blocks import HistoryRetrieval


@dataclass
class Routing:
    native: torch.Tensor
    returned: torch.Tensor
    control: torch.Tensor
    changed: torch.Tensor
    replaced: torch.Tensor
    eligible: torch.Tensor


def choose(batch, cosine, slots=16):
    valid = batch.history_has_embedding
    score = cosine.float().masked_fill(~valid[:,None,:],-2)
    count = min(score.size(-1),slots)
    base = score.topk(count,dim=-1).indices
    real, sham = base.clone(), base.clone()
    same = (batch.candidate_category[:,:,None] == batch.history_category[:,None,:]) & batch.history_mask[:,None,:]
    old = torch.arange(score.shape[-1], device=score.device)>=32
    eligible = batch.candidate_mask & ~batch.candidate_no_embedding & ~same[:,:,:32].any(-1) & (same & valid[:,None,:]).any(-1)
    coverage = same.gather(-1,base).sum(-1)
    amended = eligible & (coverage<4)
    replacements = torch.zeros_like(coverage)
    if not amended.any():
        return Routing(base,real,sham,replacements>0,replacements,eligible)
    b,i = amended.nonzero(as_tuple=True)
    native, sim = base[b,i], score[b,i]
    target = same[b,i]
    free = valid[b] & old
    free.scatter_(1,native,False)
    true_choices, sham_choices = free & target, free & ~target
    n = torch.minimum(torch.minimum(true_choices.sum(1),sham_choices.sum(1)),4-coverage[b,i])
    # Each pair of arms replaces the exact same worst-ranked nonmatching original slots.
    priority = torch.arange(count,device=base.device).expand_as(native)-count*target.gather(1,native)
    k = min(4,count)
    places = priority.topk(k,dim=1).indices
    rr,j = (torch.arange(k,device=base.device)[None,:]<n[:,None]).nonzero(as_tuple=True)
    indices = (b[rr],i[rr],places[rr,j])
    for out,allow in ((real,true_choices),(sham,sham_choices)):
        best = sim.masked_fill(~allow,-2).topk(k,dim=1).indices
        out[indices] = best[rr,j]
    replacements[b,i] = n
    return Routing(base,real,sham,replacements>0,replacements,eligible)


def selected(self,cosine,has,nslots):
    score = cosine.float().masked_fill(~has[:,None,:],-2)
    return score.gather(-1,self._slots),self._slots


def install(model):
    file = Path(inspect.getfile(HistoryRetrieval))
    content = file.read_bytes()
    if hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()!="5b41a72cdd72440ce9f4096011be47ebd378f5ca":
        raise ValueError("Different upstream HistoryRetrieval implementation")
    original = HistoryRetrieval.forward
    code = textwrap.dedent(inspect.getsource(original))
    expr = "cosine.float().masked_fill(~history_has_embedding[:, None, :], -2.0).topk(n_slots, -1)"
    if code.count(expr)!=1:
        raise ValueError("Could not locate the upstream slot selection")
    namespace = dict(original.__globals__,choose_slots=selected)
    exec(compile(code.replace(expr,"choose_slots(self,cosine,history_has_embedding,n_slots)"),str(file),"exec"),namespace)
    model.retrieval.forward=MethodType(namespace["forward"],model.retrieval)
