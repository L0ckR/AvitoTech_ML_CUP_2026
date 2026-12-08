"""Encode original item tables once, preserving the archived semantic codebook."""
from pathlib import Path
import numpy as np
from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings
from experiments.target_039.intent_switch.teacher import BOOK
from research.semantic_ids_20261118.quantize import unit,assign

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-market-calendar')

def build(label,root):
    WORK.mkdir(exist_ok=True)
    out=WORK/(label+'-sid.npy')
    if out.exists():return
    v=embeddings(root);c=np.load(BOOK)['first']
    tmp=out.with_suffix('.partial')
    code=np.lib.format.open_memmap(tmp,mode='w+',shape=(len(v),),dtype='i1')
    for s in range(0,len(v),32768):
        z=v[s:s+32768];code[s:s+len(z)]=np.where(z.any(1),assign(unit(z),c),-1)
    code.flush();del code
    tmp.replace(out)
    print(label,len(v),flush=True)

if __name__=='__main__':
    build('val',RAW_VAL)
    build('train',RAW_TRAIN)
