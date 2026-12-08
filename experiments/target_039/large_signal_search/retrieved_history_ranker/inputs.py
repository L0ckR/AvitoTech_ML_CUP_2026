"""Map our checked feed storage to the public MIT attention model."""
import sys

import torch
from torch.nn import functional as F

from .extras import NAMES, dense_extra
from .fetch_reference import DEST

sys.path.insert(0, str(DEST))
from avito_ranker.model import Batch, InputView, Ranker, RankerConfig


def new_model(width=128):
    view = InputView.from_rows([dict(file=name, scaling="clip_10") for name in NAMES])
    return Ranker(RankerConfig(view=view, d_model=width, n_heads=4))


@torch.no_grad()
def convert(block, local_ids, bank, probability=None):
    b = block.batch(local_ids)
    uid = torch.as_tensor(block.shard.uid[local_ids], device=bank.device)
    if b["hidx"].shape[1] < 3:
        # The top-three summary needs three slots even when fewer events were observed.
        missing = 3 - b["hidx"].shape[1]
        for name in ("hidx", "hcat", "htype", "hsource", "hpad"):
            b[name] = F.pad(b[name], (0, missing), value={"hidx": -1, "hpad": True}.get(name, 0))
    def lookup(idx):
        return bank[idx.long().clamp_min(0)].float().masked_fill((idx < 0)[..., None], 0.)
    cand, hist, user = lookup(b["idx"]), lookup(b["hidx"]), b["user"].float()
    cu, hu, uu = (F.normalize(x, dim=-1) for x in (cand, hist, user))
    cm, hm = ~b["pad"], ~b["hpad"]
    candidate_row = block.tensors["offset"][b["ids"], None] + torch.arange(cm.shape[1], device=bank.device)
    extra = dense_extra(b, cu, hu, cu @ hu.transpose(1, 2))
    mix = None
    if probability is not None:
        p = torch.as_tensor(probability[local_ids], device=bank.device)
        mix = torch.stack([1 - p, p, torch.zeros_like(p)], dim=1)
    batch = Batch(feed_index=b["ids"], feed_size=b["size"], history_length=b["hlen"], is_anonymous=uid == 0,
                  candidate_mask=cm, candidate_row=candidate_row.masked_fill(~cm, 0), candidate_embedding=cand,
                  candidate_unit=cu, candidate_no_embedding=cand.abs().sum(-1) == 0,
                  candidate_category=b["cat"].long(), candidate_numeric=b["x"].float(),
                  history_mask=hm, history_unit=hu, history_has_embedding=hm & (hist.abs().sum(-1) > 0),
                  history_category=b["hcat"].long(), history_event_type=b["htype"].long(),
                  history_event_source=b["hsource"].long(), user_embedding=user, user_unit=uu,
                  inputs=extra, target=b["target"].float().clamp_min(0), position=b["pos"].float(),
                  domain_mix=mix)
    return batch
