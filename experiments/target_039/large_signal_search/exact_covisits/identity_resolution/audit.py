"""Trace gained flags back to the actual donor feed and to byte-identical published rows."""
import json

import numpy as np
import polars as pl

from ..data import KEY, HIST, SHARED
from ..recent.data import WORK as RECENT
from ..release import features
from ...sequential_transducer.data import ROOT, vectors
from ...sequential_transducer.stage import inventory
from .graph import arr
from .map_ids import HERE, WORK


def main():
    pairs=np.load(WORK/'train-known-aliases.npy')
    canonical=dict(zip(pairs[:,0].tolist(),pairs[:,1].tolist()))
    rawmap=np.fromfile(WORK/'train-equal.bin','i4').reshape(-1,2)
    row_id=arr(WORK,'train-row-id')
    idx_for_id=dict(zip(row_id[rawmap].ravel().tolist(),rawmap.ravel().tolist()))
    emb=vectors('train')
    def canon(i):return canonical.get(i,i)
    old=features.OUT['val']
    terms=arr(old,'terms')
    base_query=arr(old,'query_item');base_hist=arr(old,'history')
    qoff=arr(old,'query_off');hoff=arr(old,'hist_off')
    plans=[]
    for k in ('old','recent'):
        result=WORK/k;hit=np.flatnonzero(arr(result,'gained'))
        donors=pl.read_parquet((SHARED if k=='old' else RECENT)/'donors.parquet').sort('doc')
        ptr=arr(result,'indptr');docs=arr(result,'docs')
        c=arr(result,'query_item');h=arr(result,'history');ex=arr(result,'excluded_doc')
        for r in hit[np.linspace(0,len(hit)-1,min(len(hit),16),dtype=int)]:
            g=np.searchsorted(qoff,r,side='right')-1
            cc=c[r];hh=set(h[hoff[g]:hoff[g+1]])-{cc}
            cand=set(docs[ptr[cc]:ptr[cc+1]])-{ex[g]}
            available=set()
            for v in hh:available.update(docs[ptr[v]:ptr[v+1]])
            doc=int(min(cand&available))
            plans.append((k,donors[KEY][doc],int(terms[base_query[r]]),set(terms[base_hist[hoff[g]:hoff[g+1]]].tolist())))
    wanted=set(x[1] for x in plans)
    imps=inventory('train');rows={}
    for num,path in imps.items():
        feeds=arr(ROOT/'train'/f'{num:03d}','feed')
        chosen=wanted.intersection(feeds.tolist())
        if chosen:
            data=pl.read_parquet(path,columns=[KEY,HIST]).filter(pl.col(KEY).is_in(list(chosen)))
            rows.update({key:set(history) for key,history in data.iter_rows()})
    assert set(rows)==wanted
    checks={}
    for k,feed,c,h in plans:
        source=rows[feed]
        assert not (c in source and ((source&h)-{c}))
        cand=[x for x in source if canon(x)==canon(c)]
        counterpart=[(q,x) for q in h if canon(q)!=canon(c) for x in source if canon(x)==canon(q)]
        assert cand and counterpart
        for x in cand:
            if x!=c:np.testing.assert_array_equal(emb[idx_for_id[x]],emb[idx_for_id[c]])
        for q,x in counterpart:
            if x!=q:np.testing.assert_array_equal(emb[idx_for_id[x]],emb[idx_for_id[q]])
        checks[k]=checks.get(k,0)+1
    (HERE/'audit.json').write_text(json.dumps(dict(resolved_new_witnesses_in_original_donor_feed=checks,
            missing_original_exact_edge=True,all_substitutions_equal_across_128_bytes=True),indent=2)+'\n')


if __name__=='__main__':main()
