"""Attach bounded co-visit and event counts without loading any full-source feature."""
from dataclasses import replace
import numpy as np
import torch
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training.train import TrainingRecipe
from ..fdx16p20.encoder_memory import HostArray
from .covis import NAMES,OUT
from .native import JoinedInputs

PREFIX='bounded_cv_'

def expanded(base):
    recipe=TrainingRecipe.read(recipe_dir()/'student_wide.toml')
    cols=tuple(replace(c,file=PREFIX+c.file) for c in recipe.model.view.columns if c.file in NAMES)
    if tuple(c.file[len(PREFIX):] for c in cols)!=NAMES:raise ValueError('Canonical FDX co-visit fields changed')
    return InputView(base.columns+cols)

def attach(split,data,base,feeds=None):
    raw=np.load(OUT/f'{split}.npy',mmap_mode='r')
    with np.load(OUT/f'{split}-roster.npz') as s:
        if feeds is None:feeds=np.arange(len(s['ids']))
        pos=np.searchsorted(s['ids'],feeds)
        if not np.array_equal(s['ids'][pos],feeds):raise ValueError('Missing source history features')
        off=s['off'][pos];n=s['off'][pos+1]-off
    if not np.array_equal(n,data.feed_sizes):raise ValueError('Mismatched candidate counts')
    view=expanded(base)
    columns=view.columns[-len(NAMES):]
    x=np.empty((data.n_candidates,len(columns)),dtype='f2')
    for j in range(0,len(n),512):
        sl=slice(j,j+512);m=n[sl];ix=np.arange(m.sum())+np.repeat(off[sl]-(m.cumsum()-m),m)
        block=raw[ix]
        start=data.candidate_offsets[j]
        for k,c in enumerate(columns):x[start:start+len(block),k]=c.scale(block[:,k])
    if data.device.type=='cuda' and torch.cuda.mem_get_info(data.device)[0]<x.nbytes+4*(1<<30):
        extra=HostArray(x,data.device)
    else:
        extra=torch.from_numpy(x).to(data.device)
    data.inputs=JoinedInputs(data.inputs,extra)
    data.view=view
    return data
