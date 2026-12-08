"""Cross-item statistics from the pre-validation catalog. Neither targets nor evaluation IDs enter a block's features."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-source-catalog-blocks')
CAT=Path('/tmp/avito-catalog-demand')
COLS=['items','hist0','hist1','shows0','shows1','type','origin']
BLOCK=256
def load(key):
    return np.load(CAT/(key+'.npy'),mmap_mode='r')
def fold(ids):
    x=ids.astype('uint32')
    x^=x>>16
    x*=np.uint32(0x7feb352d)
    return ((x^(x>>15)) & 1).astype('i4')
def main():
    ids=load('id');ix=load('ix')
    raw={k:load(k) for k in ['hist','shows','type1','actual']}
    blocks=[np.zeros((2,int(top)//BLOCK+17,7),'f8') for top in (ix.max(),ids[-1])]
    for start in range(0,len(ids),1_500_000):
        p=slice(start,start+1_500_000);ii=ids[p];ind=ix[p]
        ok=ind>=0
        ii=ii[ok];ind=ind[ok];g=fold(ii)
        values=[np.ones(len(ii),'i4'),*[raw[k][t,p][ok] for k in ('hist','shows') for t in range(2)],
                raw['type1'][:,p][:,ok].sum(0),raw['actual'][:,p][:,ok].sum(0)]
        for tbl,coords in zip(blocks,(ind,ii)):
            flat=tbl.reshape(-1,7)
            cell=g*tbl.shape[1]+coords//BLOCK
            for j,y in enumerate(values):
                flat[:,j]+=np.bincount(cell,weights=y,minlength=len(flat))
    for name,tbl in zip(('observed','control'),blocks):
        np.save(WORK/(name+'.npy'),tbl.astype('f4'))
    print('tables', [(x.shape,int(x[:,:,0].sum())) for x in blocks],flush=True)

def levels(name):
    tab=np.load(WORK/(name+'.npy'))
    padded=np.pad(tab,((0,0),(0,(-tab.shape[1])%16),(0,0)))
    return tab,padded.reshape(2,-1,16,7).sum(2)
def make(ids, known_ix, name, tables):
    good=known_ix>=0
    coords=known_ix.clip(0) if name=='observed' else ids
    f=1-fold(ids)
    out=[]
    for j,b in enumerate(tables):
        cell=(coords//(BLOCK*16**j)).clip(0,b.shape[1]-1)
        z=b[f,cell]; nn,h0,h1,s0,s1,typ,act=z.T
        # A numerical prior has one fixed unit; all ratios are driven by multiple unrelated items.
        out.extend([(h1+1)/(h0+h1+2),(s1+1)/(s0+s1+2),np.log1p((s0+s1)/(nn+1)),np.log1p((h0+h1)/(nn+1)),(act+1)/(typ+2)])
    return np.where(good[:,None],np.column_stack(out),0).astype('f4')
if __name__=='__main__':
    main()
