"""Replay original event lists in oldest-first order and compare every per-listing channel."""
import ctypes as ct
import json
from pathlib import Path
import numpy as np
import polars as pl
from .data import FILES,KEY,HIST,KIND,SOURCE,CAT,WORK,HERE,NAMES


def py_profile(feed,events,terms):
    n=len(terms);stats=np.zeros((n,10),'i4')
    depth=np.full(n,1000,'i4');category=np.ones(n,'i4')*-1
    for j in reversed(range(len(events[0]))):
        key,cat,ty,so=[int(z[j]) if z[j] is not None else -1 for z in events]
        if key<=0:continue
        i=np.searchsorted(terms,key);current=stats[i]
        higher=int(2<=ty<=9 and so==1)
        if current[1] and 1<=ty<=9:
            current[3]=1;current[4]+=1;current[5]|=higher;depth[i]=j;category[i]=cat
        current[7]|=higher;current[0]=1
        if ty==1:current[1]=1;current[2]+=1
    stats[:,6]=stats[:,5]
    eligible=np.flatnonzero(stats[:,3]>0);cells={}
    for i in eligible:
        g=(category[i]*3+int(depth[i]>=32)+int(depth[i]>=96))*2+int(stats[i,4]>1)
        cells.setdefault(g,[]).append(i)
    for g,rows in cells.items():
        width=len(rows)
        if width<2:continue
        h=(int(feed)*0x9e3779b9 + int(g)*0x7feb352d)&0xffffffff
        h^=h>>16;h=(h*0x846ca68b)&0xffffffff;h^=h>>16
        shift=1+h%(width-1)
        b=stats[rows,5];stats[rows,6]=np.roll(b,-shift)
        if 0<b.sum()<width:stats[rows,8]=b;stats[rows,9]=stats[rows,6]
    return stats


def main():
    rng=np.random.default_rng(519882);run=ct.CDLL(str(WORK/'collect.so')).collect
    integral=np.ctypeslib.ndpointer(dtype='i4',flags='C_CONTIGUOUS')
    run.argtypes=[ct.c_int]*3+[integral]*10+[np.ctypeslib.ndpointer(dtype='i8',flags='C_CONTIGUOUS')]
    checked=np.zeros(10,'i8');profiles=0;actions=0;candidate_fields=[HIST,CAT,KIND,SOURCE]
    # For tiny fixture calls replace million-scale raw IDs by their monotone positive ranks;
    # this preserves all orderings and within-profile shuffles, and allows every row to be checked.
    for p in rng.choice(FILES,8,replace=False):
        frame=pl.read_parquet(p,columns=[KEY,*candidate_fields]).sample(n=35,seed=82371)
        for row in frame.iter_rows(named=True):
            events=[row[k] or [] for k in candidate_fields];n=len(events[0])
            if not n:continue
            terms=np.unique([a for a in events[0] if a is not None and a>0])
            if not len(terms):continue
            ids=np.array([np.searchsorted(terms,i)+1 if i is not None and i>0 else -1 for i in events[0]],'i4')
            others=[np.array([-1 if k is None else k for k in seq],'i4') for seq in events[1:]]
            lut=np.arange(-1,len(terms),dtype='i4')
            real=np.zeros((3,2,len(terms),10),'i4');total=np.zeros((3,2,15),'i8')
            i4=lambda x:np.asarray(x,dtype='i4')
            key=row[KEY]
            run(1,len(terms),len(lut),lut,i4([0,n]),ids,*others,i4([1]),i4([0]),i4([key]),real,total)
            expected=py_profile(key,events,terms)
            np.testing.assert_array_equal(expected,real[0,0])
            profiles+=1;actions+=n;checked+=expected.sum(0)
    report={'original_donor_histories':profiles,'raw_events_checked':actions,'per_user_item_replay':dict(zip(NAMES,checked.tolist())),
      'different_user_item_channel_values':0,'method':'Python reverse chronological scan of unmodified input events, compared all ten counts per listing, including the deterministic stratified permutation.'}
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':main()
