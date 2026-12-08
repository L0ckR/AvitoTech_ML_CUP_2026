"""Encode the complete released embedding tables once with the original train-only RQ codebook."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.semantic_ids_20261118.quantize import HERE as BOOK, encode, load_vectors
from ...market.graph import RAW_TRAIN, RAW_VAL
from ..data import WORK

HERE=Path(__file__).resolve().parent

def main(split):
    root={'train':RAW_TRAIN,'val':RAW_VAL,'test':RAW_TRAIN.parent/'test'}[split]
    emb=load_vectors(root)
    with np.load(BOOK/'codebooks.npz') as z:
        books=[z[k].astype('f4') for k in ('first','second')]
    gpu=[torch.from_numpy(b).cuda() for b in books]
    prior=[b.square().sum(1) for b in gpu]
    torch.backends.cuda.matmul.allow_tf32=False
    target=WORK/('rq-'+split+'.npy')
    part=target.with_suffix('.partial.npy')
    out=np.lib.format.open_memmap(part,mode='w+',dtype='i2',shape=(len(emb)+1,))
    for a in range(0,len(emb),131072):
        x=torch.from_numpy(emb[a:a+131072].copy()).cuda().float()
        norm=x.norm(dim=1);x=x/norm.clamp_min(1e-12)[:,None]
        codes=[]
        for book,bias in zip(gpu,prior):
            idx=(2*(x@book.T)-bias).argmax(1)
            codes.append(idx);x=x-book[idx]
        s=torch.where(norm>0,64*codes[0]+codes[1],-1)
        out[a:a+len(s)]=s.short().cpu().numpy()
    out[-1]=-1
    rng=np.random.default_rng(238339)
    rows=rng.choice(len(emb),size=min(65536,len(emb)),replace=False)
    yy=encode(emb[rows],books)
    expected=np.where(yy[:,0]>=0,64*yy[:,0]+yy[:,1],-1)
    agree=(expected==out[rows]).mean()
    assert agree>.9999
    out.flush();del out;part.replace(target)
    (HERE/(split+'-codes.json')).write_text(json.dumps(dict(rows=len(emb),checked=len(rows),agreement=agree),indent=2)+'\n')
    print(split,len(emb),agree,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('split',choices=['train','val','test'],nargs='+')
    for name in parser.parse_args().split:main(name)
