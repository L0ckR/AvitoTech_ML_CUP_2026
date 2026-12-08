"""Count the actual rolled donor masks in the deterministic source batch schedule."""
from collections import Counter
import hashlib
import json

import numpy as np

from ..batches import batches
from .count import HERE, load, masks


class Metadata:
    def __init__(self,size):
        self.size=size
    def __len__(self):
        return len(self.size)


def calculate(seed=42,batch_size=128):
    excluded=np.unique(np.concatenate([load('val',k,'uid') for k in range(64)]))
    excluded=excluded[excluded>0]
    windows={};total=Counter()
    for part in range(512):
        uid=load('train',part,'uid')
        shard=Metadata(load('train',part,'size'))
        permit=np.flatnonzero(~np.isin(uid,excluded))
        rng=np.random.default_rng(654813+part+seed)
        ix=load('train',part,'hidx'); ct=load('train',part,'hcat'); lens=load('train',part,'hlen')
        seq=[]
        for indices in batches(shard,permit,batch_size,rng,True):
            seq.append(indices)
            idx=ix[indices]; cat=ct[indices]; buyers=uid[indices]
            adj=masks(idx,lens[indices])[2]
            target=idx[:,:-1]; donor=np.roll(target,1,axis=0)
            users=(buyers>0)&(np.roll(buyers,1)>0)&(buyers!=np.roll(buyers,1))
            matched=adj & users[:,None] & (donor>=0) & (donor!=target) & (donor!=idx[:,1:])
            count=(matched & (cat[:,:-1]==np.roll(cat[:,:-1],1,axis=0))).sum()
            total.update(adjacent=int(adj.sum()),cross_eligible=int(matched.sum()),cross_same_category=int(count))
        if part<16:
            card=json.loads((HERE.parent/f'source-16-{seed}.json').read_text())
            expected=next(row['order_hash'] for row in card['shard_reports'] if row['part']==part)
            obs=load('train',part,'feed')[np.concatenate(seq)].tobytes()
            assert hashlib.sha256(obs).hexdigest()==expected
        if part+1 in (16,128,512):windows[part+1]=dict(total)
    output=dict(seed=seed,batch_size=batch_size,first_16_source_order_verified=True,milestones=windows)
    (HERE/'cross.json').write_text(json.dumps(output,indent=2)+'\n')
    print(windows,flush=True)


if __name__=='__main__':calculate()
