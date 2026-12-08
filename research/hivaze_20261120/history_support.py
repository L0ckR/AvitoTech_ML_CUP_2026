"""Count availability of candidate-specific neighbours in our own validated history archive."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=Path('/tmp/avito-supervised-item-identity/trajectory-choice/val')
DATA=Path('/tmp/avito-metric-policy/data.npz')

def main():
    z=np.load(DATA)
    def load(name):return np.load(SOURCE/(name+'.npy'),mmap_mode='r')
    f,i,off,y=(z[k] for k in ('f','i','off','y'))
    assert np.array_equal(f,load('feed')) and np.array_equal(i,load('item'))
    cos=load('cos'); assert cos.shape==(len(i),128)
    n=np.empty(len(i),'i2'); high=np.empty(len(i),'f4')
    for lo in range(0,len(i),16384):
        q=cos[lo:lo+16384]
        n[lo:lo+len(q)]=(q!=-128).sum(1)
        high[lo:lo+len(q)]=q.max(1)/127.
    out={'history_window':128,'all_rows':len(i),'waves':{}}
    for name in ('early','late'):
        row=np.repeat(z[name],np.diff(off))
        sel=row&(n>=16)
        val=dict(candidates=int(sum(row)),positive=int(y[row].sum()),sixteen_available=int(sel.sum()),
                 sixteen_available_positives=int(y[sel].sum()),
                 max_cos_at_least_09=int((sel&(high>=.9)).sum()),
                 max_cos_at_least_09_positives=int(y[sel&(high>=.9)].sum()))
        out['waves'][name]=val
    (HERE/'history-support.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)

if __name__=='__main__':main()
