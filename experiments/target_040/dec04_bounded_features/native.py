"""Expose bounded, source-aligned item and graph features to the native ranker."""
import numpy as np
import torch
from avito_ranker.model.inputs import InputColumn, InputView
from .collect import OUT
from .priors import COLS
from ..dec04_signal.graph_features import BASIC,AGG

GRAPH=[*BASIC,*['cold_'+n for n in AGG],*['mixed_'+n for n in AGG]]
NAMES=[*COLS,*GRAPH]


def view(base):
    extra=tuple(InputColumn('bounded_'+n,'clip_10',rank_and_z=n in ('log_history_users','response_vs_slots','cold_top3','mixed_top3','mixed_session_mean'))
                for n in NAMES)
    return InputView(base.columns+extra)


class JoinedInputs:
    def __init__(self, base, extra):
        self.base=base
        self.extra=extra

    def __getitem__(self,key):
        return torch.cat((self.base[key],self.extra[key]),dim=-1)


def attach(split,data,base,feeds=None):
    if split=='train':
        with np.load(OUT/'roster.npz') as membership:
            positions=np.searchsorted(membership['ids'],feeds)
            if not np.array_equal(membership['ids'][positions],feeds):raise ValueError('Missing source graph features')
            starts=membership['starts'][positions]
            sizes=membership['starts'][positions+1]-starts
            if not np.array_equal(sizes,data.feed_sizes):raise ValueError('Source feature offsets mismatch')
        graph=OUT/'disjoint/train-graph.npy'
    else:
        graph=OUT/'disjoint'/f'{split}-graph.npy'
        starts=data.candidate_offsets
        sizes=data.feed_sizes
    a,b=[np.load(f,mmap_mode='r') for f in (OUT/f'{split}-priors.npy',graph)]
    if a.shape[0]!=b.shape[0] or a.shape[1]+b.shape[1]!=len(NAMES):raise ValueError('Invalid side inputs')
    extra=torch.empty((data.n_candidates,len(NAMES)),dtype=torch.float16,device=data.device)
    for i in range(0,len(sizes),512):
        sl=slice(i,i+512); n=sizes[sl]
        source=np.arange(n.sum())+np.repeat(starts[sl]-(np.cumsum(n)-n),n)
        start=data.candidate_offsets[i]
        x=np.column_stack([a[source],b[source]]).clip(-10,10).astype('f2')
        if not np.isfinite(x).all():raise ValueError('Nonfinite additional inputs')
        extra[start:start+len(x)]=torch.from_numpy(x)
    data.inputs=JoinedInputs(data.inputs,extra)
    data.view=view(base)
    return data
