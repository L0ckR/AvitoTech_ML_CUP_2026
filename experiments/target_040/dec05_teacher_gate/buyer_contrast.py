"""Train the native FDX to attribute an observed slate choice to its actual buyer's context."""
from dataclasses import fields, replace

import numpy as np
import torch
from torch.nn import functional as F

from . import pseudo_tune, student

OUT = student.DEST / "buyer-contrast"
ARMS = ("factual_buyer", "random_orientation")


def paired_buyers(data):
    users = np.asarray(data.user_ids, dtype="i8")
    n = np.asarray(data.history_lengths)
    cats = data.history_category[data.history_offset.clamp_max(data.n_history - 1)].numpy()
    # Nearby history lengths and the latest category are shared with the negative.
    groups = {}
    for i in np.flatnonzero((users > 0) & (n > 0)):
        key = (int(cats[i]), int(np.searchsorted([8, 32, 64, 128], n[i])))
        groups.setdefault(key, []).append(i)
    rng = np.random.default_rng(student.SEED + 14441)
    donor = np.full(len(users), -1, "i8")
    for group in groups.values():
        members = rng.permutation(group)
        for shift in range(1, min(5,len(members))):
            other = np.roll(members, shift)
            good = (donor[members] < 0) & (users[members] != users[other])
            donor[members[good]] = other[good]
    keep = donor >= 0
    if np.any(users[keep] == users[donor[keep]]) or np.any(cats[keep] != cats[donor[keep]]):
        raise ValueError("Invalid matched buyer controls")
    return donor


def replace_buyer(source, donor):
    names = [f.name for f in fields(source) if f.name.startswith("history_") or f.name.startswith("user_")]
    return replace(source, **{k: getattr(donor,k) for k in names}, is_anonymous=donor.is_anonymous)


class BuyerContrast:
    def __init__(self,data,device,arm):
        self.data = data
        self.donor = paired_buyers(data)
        self.placebo = arm == ARMS[1]
        self.rng = torch.Generator().manual_seed(student.SEED + 14442)
        self.counts = {"valid":0,"wrong_orientation_placebo":0}

    def draw(self,b):
        ids = self.donor[b.feed_index.numpy()]
        keep = torch.from_numpy(ids >= 0) & ((b.target*b.candidate_mask).sum(1)>0)
        if not keep.any():
            return None
        donors = self.data.gather(np.where(ids >= 0,ids,b.feed_index.numpy()))
        reverse = torch.rand(len(ids),generator=self.rng) < .5
        self.counts["valid"] += int(keep.sum())
        self.counts["wrong_orientation_placebo"] += int((reverse & keep).sum())
        return b,donors,keep,reverse

    def backward(self,model,draw,device):
        b, donor, keep, reverse = draw
        b = student.memory_batch(b,device)
        swap = student.memory_batch(replace_buyer(b,donor),device)
        truth, mask = b.target.float(), b.candidate_mask
        target = truth / truth.sum(1,keepdim=True).clamp_min(1.)
        # Disable dropout for both views so its randomness cannot identify a buyer.
        model.eval()
        with torch.autocast(device.type,dtype=torch.bfloat16):
            correct = model(b).float().masked_fill(~mask,-1e4)
            alternative = model(swap).float().masked_fill(~mask,-1e4)
        gain = ((correct.log_softmax(1) - alternative.log_softmax(1)) * target).sum(1)
        if self.placebo:
            gain = torch.where(reverse.to(device), -gain, gain)
        (.20*(F.softplus(-gain)*keep.to(device)).sum()/student.BATCH).backward()
        model.train()

    def state(self):
        return {"counts":self.counts,"rng":self.rng.get_state()}

    def restore(self,state):
        self.counts = state["counts"]
        self.rng.set_state(state["rng"])


if __name__=="__main__":
    pseudo_tune.main(OUT,ARMS,buyer=True)
