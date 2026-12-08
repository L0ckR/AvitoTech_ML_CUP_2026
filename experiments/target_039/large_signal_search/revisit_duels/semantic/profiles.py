"""Personal recent view topics and an independently matched other person's view topics."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..data import WORK, VAL, TEST, KEY, CAT, KIND

HERE=Path(__file__).resolve().parent

def pair_histories(split,meta,feed):
    root={'val':VAL,'test':TEST}[split]
    book=np.load(WORK/('rq-'+split+'.npy'),mmap_mode='r')
    ix='history__item_id__embedding_idx'
    d=pl.read_parquet(str(root/'*.parquet'),columns=[KEY,ix,CAT,KIND]).sort(KEY)
    assert np.array_equal(meta[KEY],d[KEY])
    histories=[];main=[];length=[]
    for emb,kind,cat in d.select(ix,KIND,CAT).iter_rows():
        if not emb: histories.append(np.empty(0,'i4'));main.append(-1);length.append(0);continue
        v=np.asarray(emb,dtype='i4');c=np.asarray(cat,dtype='i4');k=np.asarray(kind)
        proper=(k==1)&(v>=0)&(c>=0)
        positions=np.flatnonzero(proper)
        positions=positions[book[v[positions]]>=0][:32]
        topics=c[positions]*4096+book[v[positions]].astype('i4')
        histories.append(np.unique(topics));length.append(len(positions))
        main.append(int(c[positions[0]]) if len(positions) else -1)
    ids=meta['user_id'].to_numpy()
    key=np.array(main)*16+np.digitize(length,[1,4,8,16,24,32])
    sham=np.full(len(key),-1,'i4')
    for g in np.unique(key):
        members=np.flatnonzero(key==g)
        shuffled=np.random.default_rng(62739+int(g)).permutation(members)
        for j,a in enumerate(shuffled):
            for step in range(1,len(shuffled)):
                b=shuffled[(j+step)%len(shuffled)]
                if ids[a]<=0 or ids[a]!=ids[b]:sham[a]=b;break
    null=[histories[j] if j>=0 else np.empty(0,'i4') for j in sham]
    combined=histories+null
    n=list(map(len,combined))
    report=dict(queries=len(key),matched=int((sham>=0).sum()),
                identical_histories=sum(np.array_equal(a,b) for a,b in zip(histories,null)),
                nonempty=sum(bool(len(h)) for h in histories),unique_codes=sum(n[:len(key)]))
    (HERE/(split+'-profiles.json')).write_text(json.dumps(report,indent=2)+'\n')
    return np.r_[0,np.cumsum(n)].astype('i8'),np.concatenate(combined),np.r_[feed,feed+len(key)].astype('i4')
