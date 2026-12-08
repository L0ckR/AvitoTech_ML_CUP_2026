"""Store unique buyer/listing interactions and select anchors solely by donor popularity."""
from pathlib import Path
import json

import numpy as np
import polars as pl
from ..exact_covisits.data import SHARED,FILES,KEY,HIST

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-cross-category-audience')
BOUND=2_147_483_647

def main():
    WORK.mkdir(exist_ok=True)
    donors=pl.read_parquet(SHARED/'donors.parquet').sort('doc')
    keys=donors[KEY].to_numpy()
    counts=np.zeros(112_000_000,'i4')
    n=0
    with (WORK/'edges.bin').open('wb') as handle:
        for j,p in enumerate(FILES):
            data=pl.read_parquet(p,columns=[KEY,HIST])
            fk=data[KEY].to_numpy();idx=np.searchsorted(keys,fk)
            use=keys[idx.clip(max=len(keys)-1)]==fk
            pairs=(data.with_columns(pl.Series('doc',idx.astype('i4'))).filter(pl.Series(use))
                   .select('doc',HIST).explode(HIST).filter(pl.col(HIST)>0)
                   .unique(['doc',HIST],maintain_order=True))
            vec=pairs[HIST].to_numpy()
            if len(vec) and vec.max()>=len(counts):
                counts.resize(int(vec.max())+1,refcheck=False)
            vals,num=np.unique(vec,return_counts=True)
            counts[vals]+=num.astype('i4')
            pairs.select('doc',HIST).to_numpy().astype('i4').tofile(handle)
            n+=len(vec)
            if (j+1)%128==0:print(j+1,n,flush=True)
    size=250_000
    threshold=int(counts[np.argpartition(counts,-size)[-size:]].min())
    chosen=np.flatnonzero(counts>threshold)
    chosen=np.sort(np.r_[chosen,np.flatnonzero(counts==threshold)[:size-len(chosen)]]).astype('i4')
    assert len(chosen)==size and n==int(counts.sum()) and n<BOUND
    np.save(WORK/'landmarks.npy',chosen)
    np.save(WORK/'counts.npy',counts)
    report=dict(buyers=len(donors),edges=n,listings=int((counts>0).sum()),landmarks=size,
                cutoff_at=threshold,landmark_edges=int(counts[chosen].sum()))
    (HERE/'graph.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)
if __name__=='__main__':main()
