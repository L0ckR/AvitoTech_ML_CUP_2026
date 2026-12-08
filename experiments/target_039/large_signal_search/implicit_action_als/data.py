import ctypes as ct
import json
import subprocess
from pathlib import Path
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from ..cross_category_audience.stage import WORK as ORIGINAL
from ..exact_covisits.data import WORK as EXACT, SHARED
from ..exact_covisits.release.features import VAL
HERE=Path(__file__).resolve().parent;WORK=Path('/tmp/avito-implicit-action-als');WORK.mkdir(exist_ok=True)
RECENT=Path('/tmp/avito-analog-witness/recent');FREQ=3;HEAD=65536
def lib():
    file=WORK/'pack.so'
    subprocess.run(['g++','-O3','-shared','-fPIC',str(HERE/'pack.cpp'),'-o',str(file)],check=True)
    return ct.CDLL(str(file))
def graph():
    pop=np.load(ORIGINAL/'counts.npy',mmap_mode='r')
    prior=np.load(ORIGINAL/'landmarks.npy')
    head=np.sort(prior[np.lexsort((prior,-pop[prior]))[:HEAD]])
    terms=np.load(EXACT/'terms.npy')
    ids=np.union1d(terms[pop[terms]>=FREQ],head)
    count=pop[ids].astype('i4')
    mapping=np.full(len(pop),-1,'i4');mapping[ids]=np.arange(len(ids),dtype='i4')
    offsets=np.r_[0,count.cumsum()].astype('i4');temp=offsets[:-1].copy()
    edges=np.memmap(ORIGINAL/'edges.bin',mode='r',dtype='i4').reshape(-1,2)
    docs=np.lib.format.open_memmap(WORK/'docs.npy','w+',dtype='i4',shape=(int(offsets[-1]),))
    ls=lib().fill;ptr=np.ctypeslib.ndpointer(dtype='i4',flags='C_CONTIGUOUS')
    ls.argtypes=[ct.c_int64,ptr,ptr,ptr,ptr]
    ls(len(edges),edges,mapping,temp,docs)
    assert np.array_equal(temp,offsets[1:])
    nuser=int(json.loads((HERE.parent/'cross_category_audience/graph.json').read_text())['buyers'])
    mat=csr_matrix((np.ones(len(docs),'u1'),docs,offsets),shape=(len(ids),nuser))
    mat.sort_indices();docs[:]=mat.indices;headpos=np.searchsorted(ids,head);m=mat[headpos].tocsr();r=m.T.tocsr()
    np.savez(WORK/'graph.npz',ids=ids,offsets=offsets,head=headpos.astype('i4'),uoff=r.indptr,uit=r.indices,ioff=m.indptr,iuser=m.indices)
    stat=dict(all_users=nuser,factor_ids=len(ids),head_ids=len(head),min_head_degree=int(pop[head].min()),head_edges=int(r.nnz),projected_edges=len(docs),
              nonempty_users=int((np.diff(r.indptr)>0).sum()),old_end=int(pl.read_parquet(SHARED/'donors.parquet',columns=['timestamp'])['timestamp'].max()))
    (HERE/'graph.json').write_text(json.dumps(stat,indent=2)+'\n');print(stat,flush=True)
if __name__=='__main__':graph()
