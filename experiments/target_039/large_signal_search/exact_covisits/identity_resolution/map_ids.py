"""Full candidate and untruncated history census for split-local embedding row identities."""
import ctypes
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from ...sequential_transducer.data import RAW, vectors
from ...sequential_transducer.stage import inventory
from ...target_guided_updates.evaluate import FIT_END, TUNE_END

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-identity-resolution')
SOURCES = {'candidate': ('item_id','item_id__embedding_idx'), 'history': ('history__item_id','history__item_id__embedding_idx')}
FIELDS = ('occurrences','absent_id','id_zero','absent_id_known_index','known_id_known_index','known_id_missing_index')
INT = ctypes.POINTER(ctypes.c_int32)
U8 = ctypes.POINTER(ctypes.c_uint8)
LONG = ctypes.POINTER(ctypes.c_int64)


def run(split):
    library = ctypes.CDLL(str(WORK/'map.so'))
    update=library.update
    update.argtypes=[INT,INT,ctypes.c_size_t,INT,INT,U8,ctypes.c_size_t,ctypes.c_size_t,LONG]
    update.restype=ctypes.c_int
    n=len(vectors(split))
    names=np.zeros(n,'i4')
    rows=np.zeros(128_000_000,'i4')
    hidden=np.zeros(n,'u1')
    sums={k:np.zeros(6,'i8') for k in SOURCES}
    missing={k:np.zeros(2,'i8') for k in SOURCES}
    nfeeds=0;min_t=2**31-1;max_t=0
    paths=inventory(split)
    # All training impressions predate the entire official validation. On the validation
    # split acquire identity associations using only impressions before both outer waves.
    for _,path in sorted(paths.items()):
        df=pl.read_parquet(path,columns=['timestamp',*[c for pair in SOURCES.values() for c in pair]])
        if split=='val': df=df.filter(pl.col('timestamp')<=FIT_END)
        if not len(df):continue
        nfeeds+=len(df);min_t=min(min_t,df['timestamp'].min());max_t=max(max_t,df['timestamp'].max())
        for source,(a,b) in SOURCES.items():
            x=df.select(a,b).explode(a,b,empty_as_null=False,keep_nulls=False)
            missing[source] += x.null_count().to_numpy()[0]
            ids,idx=(np.ascontiguousarray(x[c].fill_null(-1).to_numpy(),dtype='i4') for c in (a,b))
            assert update(ids.ctypes.data_as(INT),idx.ctypes.data_as(INT),len(x),names.ctypes.data_as(INT),
                          rows.ctypes.data_as(INT),hidden.ctypes.data_as(U8),n,len(rows),sums[source].ctypes.data_as(LONG))==0
    # Groups across separate index rows are diagnostic aliases, even if there is one named ID at each index.
    edges=np.fromfile(WORK/f'{split}-equal.bin','i4').reshape(-1,2)
    reindexed=names[edges]
    resolved=reindexed[(reindexed>0).all(1)]
    known=resolved[resolved[:,0]!=resolved[:,1]]
    np.save(WORK/f'{split}-known-aliases.npy',known)
    np.save(WORK/f'{split}-row-id.npy',names)
    out=dict(split=split,feeds=nfeeds,parts=len(paths),min_timestamp=min_t,max_timestamp=max_t,
             counts={k:dict(zip(FIELDS,map(int,counts))) for k,counts in sums.items()},
             null_elements={k:dict(zip(SOURCES[k],map(int,v))) for k,v in missing.items()},
             row_index_with_one_known_id=int((names>0).sum()),row_index_with_several_known_ids=int((names<0).sum()),
             id_with_exactly_one_index=int((rows>0).sum()),id_with_multiple_index=int((rows<0).sum()),
             missing_id_indices_one_known_id=int(((hidden!=0)&(names>0)).sum()),
             missing_id_indices_no_known_id=int(((hidden!=0)&(names==0)).sum()),
             missing_id_indices_ambiguous=int(((hidden!=0)&(names<0)).sum()),
             vectors=json.loads((WORK/f'{split}-vectors.json').read_text()),
             vector_rep_edges_with_two_different_known_ids=len(known),
             vector_rep_edges_with_two_same_known_ids=len(resolved)-len(known))
    (HERE/f'{split}-identity.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))

if __name__=='__main__':
    run(sys.argv[1])
