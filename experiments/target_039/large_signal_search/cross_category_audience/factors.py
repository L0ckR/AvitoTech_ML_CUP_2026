"""Estimate collaborative coordinates from the donor-only landmark graph."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix
from .stage import HERE,WORK
from ..exact_covisits.data import WORK as EXACT

WIDTH=48
NWORK=4

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)

def multiply(mat, rhs):
    out=np.empty((mat.shape[0],rhs.shape[1]),'f4')
    def chunk(a):
        b=min(a+48_000,len(out))
        block=csr_matrix((mat.data[mat.indptr[a]:mat.indptr[b]],mat.indices[mat.indptr[a]:mat.indptr[b]],
                          mat.indptr[a:b+1]-mat.indptr[a]),shape=(b-a,mat.shape[1]))
        out[a:b]=block@rhs
    with ThreadPoolExecutor(max_workers=NWORK) as pool:
        list(pool.map(chunk,range(0,len(out),48_000)))
    return out

def whiten(x):
    gram=x.T@x
    scale,vec=np.linalg.eigh(gram.astype('f8'))
    return (x@(vec/np.sqrt(np.maximum(scale,1e-9))).astype('f4'))[:,::-1].copy()

def graph():
    meta=json.loads((HERE/'graph.json').read_text())
    landmark=np.load(WORK/'landmarks.npy')
    lookup=np.full(len(np.load(WORK/'counts.npy',mmap_mode='r')),-1,'i4')
    lookup[landmark]=np.arange(len(landmark),dtype='i4')
    both=np.memmap(WORK/'edges.bin',mode='r',dtype='i4').reshape(-1,2)
    row=[];col=[]
    for a in range(0,len(both),3_000_000):
        z=both[a:a+3_000_000];c=lookup[z[:,1]];keep=c>=0
        row.append(z[keep,0]);col.append(c[keep])
    del lookup
    row=np.concatenate(row);col=np.concatenate(col)
    assert len(row)==meta['landmark_edges']
    nd=meta['buyers'];ni=len(landmark)
    user_degree=np.bincount(row,minlength=nd);item_degree=np.bincount(col,minlength=ni)
    w=(1/np.sqrt(np.maximum(1,user_degree[row])).astype('f4')/np.sqrt(item_degree[col]).astype('f4'))
    mat=coo_matrix((w,(row,col)),shape=(nd,ni)).tocsr()
    tr=mat.T.tocsr()
    rng=np.random.default_rng(365121)
    q=whiten(rng.standard_normal((ni,WIDTH+1),dtype=np.float32))
    for j in range(5):
        q=whiten(multiply(tr,multiply(mat,q)))
        print('graph iterations',j+1,flush=True)
    u=multiply(mat,q)
    scale,rotation=np.linalg.eigh((u.T@u).astype('f8'))
    # Drop the leading degree direction. Keep the next 48 normalized singular vectors.
    basis=(rotation[:,-2::-1]/np.sqrt(scale[-2::-1]).clip(1e-8)).astype('f4')
    buyer=unit(u@basis)
    np.save(WORK/'buyers.npy',buyer)
    meta.update(dict(dimensions=WIDTH,iterations=5,buyers_with_landmarks=int((user_degree>0).sum()),
                     squared_singular_values_desc=scale[::-1].tolist()))
    (HERE/'spectrum.json').write_text(json.dumps(meta,indent=2)+'\n')

def project(postings,terms,dest):
    visits=np.memmap(postings,dtype='i4',mode='r').reshape(-1,3)
    buyer=np.load(WORK/'buyers.npy',mmap_mode='r')
    m=coo_matrix((np.ones(len(visits),'f4'),(visits[:,0],visits[:,1])),shape=(len(terms),len(buyer))).tocsr()
    factors=multiply(m,buyer)
    degree=np.diff(m.indptr)
    factors/=np.maximum(degree[:,None],1)
    np.save(dest/'item-factors.npy',factors)
    np.save(dest/'degree.npy',degree)
    print('projected',m.shape[0],int((degree>0).sum()),flush=True)

if __name__=='__main__':
    graph()
    project(EXACT/'postings.bin',np.load(EXACT/'terms.npy',mmap_mode='r'),WORK)
