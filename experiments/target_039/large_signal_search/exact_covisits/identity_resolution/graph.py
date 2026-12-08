"""Recompute both leave-one-buyer-out graphs with source-only byte-equal vector classes."""
import json
import subprocess

import numpy as np
import polars as pl

from ..recent.data import WORK as RECENT
from ..release import features
from ..data import SHARED, HIST, KEY, FILES
from .map_ids import HERE, WORK


def arr(path,key):
    return np.load(path/(key+'.npy'),mmap_mode='r')


def pack(keys,docs):
    return (keys.astype('u8') << 32) | docs.astype('u8')


def missing_edges(lookup):
    # Only aliases outside the original query vocabulary require an additional donor scan.
    out={'old':[],'recent':[]}
    edges=np.memmap(features.EDGES,'<i4',mode='r').reshape(-1,2)
    for begin in range(0,len(edges),2**21):
        doc,iid=edges[begin:begin+2**21].T
        group=lookup[iid]
        keep=group!=0
        out['old'].append(pack(group[keep]-1,doc[keep]))
    ro=pl.read_parquet(RECENT/'donors.parquet').sort('doc')
    feed=ro[KEY].to_numpy()
    assert np.array_equal(ro['doc'],np.arange(len(ro)))
    direct=np.full(int(feed.max())+1,-1,dtype='i4')
    direct[feed]=np.arange(len(feed),dtype='i4')
    for path in FILES:
        frame=pl.read_parquet(path,columns=[KEY,HIST])
        keys=frame[KEY].to_numpy()
        known=(keys>=0)&(keys<len(direct))
        d=np.full(len(keys),-1,dtype='i4')
        d[known]=direct[keys[known]]
        rows=(frame.with_columns(pl.Series('d',d)).filter(pl.col('d')>=0)
              .select('d',HIST).explode(HIST,empty_as_null=False,keep_nulls=False))
        group=lookup[rows[HIST].to_numpy()]
        keep=group!=0
        out['recent'].append(pack(group[keep]-1,rows['d'].to_numpy()[keep]))
    return {k:np.unique(np.concatenate(v)) for k,v in out.items()}


def main():
    pairs=np.load(WORK/'train-known-aliases.npy')
    child,parent=pairs[np.argsort(pairs[:,0])].T
    assert (np.diff(child)>0).all() and not np.intersect1d(child,parent).size
    banks={'old':features.OUT['val'],'recent':RECENT/'val'}
    base=banks['old'];terms=arr(base,'terms')
    def canonical(ids):
        ix=np.minimum(np.searchsorted(child,ids),len(child)-1)
        return np.where(child[ix]==ids,parent[ix],ids)
    roots,names=np.unique(canonical(terms),return_inverse=True)
    active=np.unique(np.r_[child,parent])
    absent=active[~np.isin(active,terms)]
    replicas=canonical(absent)
    ix=np.searchsorted(roots,replicas).clip(max=len(roots)-1)
    useful=roots[ix]==replicas
    top_id=max(len(np.load(features.EDGES.parent/'counts.npy',mmap_mode='r')),int(active.max()+1),112_000_000)
    alias_to_present_group=np.zeros(top_id,'i4')
    alias_to_present_group[absent[useful]]=ix[useful]+1
    extra=missing_edges(alias_to_present_group)
    group_names={}
    for k,bank in banks.items():
        out=WORK/k
        out.mkdir(exist_ok=True)
        np.testing.assert_array_equal(arr(bank,'terms'),terms)
        ptr,docs=arr(bank,'indptr'),arr(bank,'docs')
        internal=np.repeat(names.astype('i4'),np.diff(ptr))
        edge=np.unique(np.r_[pack(internal,docs),extra[k]])
        group=(edge>>32).astype('i4')
        np.save(out/'indptr.npy',np.r_[0,np.bincount(group,minlength=len(roots)).cumsum(dtype='i8')])
        np.save(out/'docs.npy',edge.astype('i4'))
        h,c=arr(bank,'history'),arr(bank,'query_item')
        assert np.all((h>=0)&(h<len(terms))) and np.all((c>=0)&(c<len(terms)))
        np.save(out/'history.npy',names[h].astype('i4'));np.save(out/'query_item.npy',names[c].astype('i4'))
        for key in ('hist_off','query_off','excluded_doc'):
            np.save(out/(key+'.npy'),arr(bank,key))
        donors=pl.read_parquet((SHARED if k=='old' else RECENT)/'donors.parquet',columns=['doc'])
        subprocess.run([str(base/'search-exact'),str(out),str(len(donors))],check=True)
        expanded=np.fromfile(out/'flags.bin',dtype='u1').reshape(-1,2)[:,0]>0
        orig=np.fromfile(bank/'flags.bin',dtype='u1').reshape(-1,2)[:,0]>0
        np.save(out/'gained.npy',expanded&~orig)
        group_names[k]=dict(donors=len(donors),edges_before=len(docs),extra_distinct_supporting_doc_group=len(extra[k]),
                            gained=int((expanded&~orig).sum()),collapsed_self_interest_old_hits_preserved=int((~expanded&orig).sum()))
    result=dict(original_vocab=len(terms),canonical_vocab=len(roots),
                represented_terms_in_byte_equal_classes=int(np.isin(terms,active).sum()),
                extra_train_ids_with_a_query_or_history_analogue=int(useful.sum()),banks=group_names)
    (HERE/'graph.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
