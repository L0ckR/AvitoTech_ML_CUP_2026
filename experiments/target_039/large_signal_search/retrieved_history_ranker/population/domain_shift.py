"""Compare graph evidence by the independent pre-existing source-policy proxy."""
import numpy as np

from .build import HERE, atomic_json
from .features import cache_path
from ..domain import exploration
from ...sequential_transducer.data import Shard, parts


def main():
    pool=np.random.default_rng(51762).permutation(parts('train'))[:64]
    summary={}
    for split,indices in [('train',pool),('val',parts('val'))]:
        for part in indices:
            s=Shard(split,int(part)); n=s.size; off=s.offset[:-1]; y=s.target>0;k=np.add.reduceat(y.astype('i4'),off)
            v=np.load(cache_path(split,part),mmap_mode='r'); posrank=np.add.reduceat(v[:,3:6].astype('f4')*y[:,None],off,axis=0)/k[:,None]
            own=v[:,9]>0;posco=np.add.reduceat((own & y).astype('i4'),off)/k; exposco=np.add.reduceat(own.astype('i4'),off)/n
            masks={'official':np.ones(len(s),bool)}
            if split=='train':
                p=exploration(s); masks={'proxy_0_to_0.05':p<.05,'proxy_0.05_to_0.5':(p>=.05)&(p<.5),'proxy_0.5plus':p>=.5}
            for key,mask in masks.items():
                for label,take in [('all',mask),('51_to_119',mask&(n>=51)&(n<=119))]:
                    stats=summary.setdefault(f'{split}-{key}-{label}',np.zeros(6))
                    stats+=np.r_[take.sum(),posrank[take].sum(0),posco[take].sum(),exposco[take].sum()]
    result={key:dict(feeds=int(v[0]),positive_ranks=(v[1:4]/max(1,v[0])).tolist(),
                     positive_covisit=float(v[4]/max(1,v[0])),row_covisit=float(v[5]/max(1,v[0]))) for key,v in summary.items()}
    atomic_json(HERE/'domain-shift.json',result);print(result,flush=True)


if __name__=='__main__':main()
