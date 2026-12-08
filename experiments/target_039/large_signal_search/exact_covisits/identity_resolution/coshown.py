"""Count separately named items with identical vectors appearing in the same production slate."""
import json

import numpy as np
import polars as pl

from ...sequential_transducer.data import ROOT, parts, vectors
from .map_ids import HERE, WORK


def main():
    pairs=np.fromfile(WORK/'train-equal.bin',dtype='i4').reshape(-1,2)
    table=np.zeros(len(vectors('train')),'i4')
    unique,group=np.unique(pairs[:,1],return_inverse=True)
    table[unique]=np.arange(1,len(unique)+1)
    table[pairs[:,0]]=group+1
    frames=[]
    for shard in parts('train'):
        root=ROOT/'train'/f'{shard:03d}'
        def read(k):return np.load(root/(k+'.npy'),mmap_mode='r')
        idx=read('idx')
        mapped=table[np.maximum(idx,0)]
        mapped[idx<0]=0
        hits=np.flatnonzero(mapped)
        contexts=np.searchsorted(read('offset'),hits,side='right')-1
        frames.append(pl.DataFrame(dict(feed=read('feed')[contexts],item=read('iid')[hits],group=mapped[hits],category=read('cat')[hits])))
    selected=pl.concat(frames)
    local=selected.group_by('feed','group').agg(pl.col('item').n_unique().alias('items')).filter(pl.col('items')>1)
    cats=selected.unique(['group','category']).group_by('group').len()
    out=dict(candidate_occurrences_in_exact_vector_classes=len(selected),distinct_candidate_ids=selected['item'].n_unique(),
             displayed_classes=selected['group'].n_unique(),feeds_with_members_of_one_class_together=local['feed'].n_unique(),
             corresponding_feed_class_pairs=len(local),largest_number_of_distinct_members_in_single_slate=local['items'].max() or 0,
             displayed_classes_with_multiple_observed_categories=cats.filter(pl.col('len')>1).height)
    (HERE/'simultaneous-items.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
