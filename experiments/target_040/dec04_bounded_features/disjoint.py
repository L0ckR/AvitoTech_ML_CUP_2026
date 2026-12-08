"""Fit an item graph on separate buyers before learning source ranking weights."""
import json
import numpy as np
from .collect import OUT
from ..dec04_signal import collaborative as graph
from ..dec04_signal.graph_features import extract

def main():
    directory=OUT/'disjoint'
    if graph.DISK.resolve()!=directory.resolve():
        raise ValueError('Set AVITO_COLLAB_CACHE to the separate disjoint output directory')
    directory.mkdir(exist_ok=True,parents=True)
    with np.load(OUT/'roster.npz') as data: excluded=data['ids']
    if not (directory/'receipt.json').exists(): graph.basis(exclude_ids=excluded)
    ids=np.load(directory/'fit-fidx.npy')
    if np.isin(ids,excluded).any(): raise ValueError('Source targets in item graph')
    if not (directory/'cold.npz').exists(): graph.cold()
    for split in ('val','test','train'):
        file=directory/f'{split}-graph.npy'
        if not file.exists():extract(split,excluded if split=='train' else None,file)
    (directory/'complete.json').write_text(json.dumps(dict(donor_feeds=len(ids),ranker_pool=len(excluded),
        excluded='all ranking-source feeds and all their positive buyer IDs, plus known val/test buyers'),indent=2)+'\n')

if __name__=='__main__':main()
