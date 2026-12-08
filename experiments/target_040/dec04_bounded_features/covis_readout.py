"""Test bounded co-visits and typed popularity as additional source-only evidence."""
import json
import numpy as np
from ..dec04_ensemble.mixer import C,HOST,layout
from ..dec04_neighbour.evaluate import CONTROLS,run
from .covis import OUT

def main():
    directory=OUT/'readout';directory.mkdir(exist_ok=True,parents=True)
    for s in ('val','test'):
        x=np.load(OUT/f'{s}.npy',mmap_mode='r')
        q=np.log1p(x)
        mix=q[:,4:8]-q[:,3:4]
        z=np.column_stack([q,mix,q[:,2]*q[:,3],q[:,2]*(q[:,6]+q[:,7]),(x[:,0]>0).astype('f4')])
        np.save(directory/f'{s}-features.npy',z.astype('f4'))
    CONTROLS['e125']=(C/'dec04_neural/e125-checkpoints/source-{split}.npy',HOST/'dec04_ensemble/strict-bounded')
    for name in ('e125','fdx'):run(name,directory)

if __name__=='__main__':main()
