"""Select disjoint earlier contexts and exchangeable historical actions of the same buyer."""
import ctypes
import json
from pathlib import Path
import subprocess
import numpy as np
import polars as pl
from ..organic_choices.data import CUT,H,snapshots
from ..market.graph import ROSTER,RAW_TRAIN,embeddings
from ..choice_expert.data import write

WORK=Path('/tmp/avito-within-buyer')
HERE=Path(__file__).resolve().parent


def main():
    WORK.mkdir(exist_ok=True)
    so=WORK/'pairs.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(HERE/'pairs.cpp'),'-o',str(so)],check=True)
    choose=ctypes.CDLL(str(so)).select_pairs
    choose.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*10
    choose.restype=None
    vectors=embeddings(RAW_TRAIN);files=list(json.loads(ROSTER.read_text()).values())
    snap,audit=snapshots(files)
    output=[]; replay=[]
    for ordinal,path in enumerate(files):
        frame=(pl.scan_parquet(path).select('feed_id',*H)
                .filter(pl.col('feed_id').is_in(snap['feed_id'].implode())).collect().join(snap,on='feed_id').sort('feed_id'))
        n=len(frame)
        lens=frame[H[0]].list.len().fill_null(0).to_numpy(); offsets=np.r_[0,np.cumsum(lens)].astype('i4')
        flat=frame.filter(pl.col(H[0]).list.len()>0).select(H).explode(H)
        arrays=[np.ascontiguousarray(flat[col].fill_null(-1).to_numpy(),dtype='i4' if j<2 else 'i1') for j,col in enumerate(H)]
        assert offsets[-1]==len(flat) and (arrays[1]<len(vectors)).all()
        target=np.full((n,2),-1,'i4'); ctx=np.full((n,2,16),-1,'i4'); sim=np.zeros(n,'f4')
        choose(n,*[ctypes.c_void_p(p.ctypes.data) for p in (offsets,*arrays,vectors,target,ctx,sim)])
        rows=np.flatnonzero(target[:,0]>=0)
        contexts=ctx[rows].reshape(-1,16); ix=target[rows].reshape(-1)
        token=contexts.clip(0)
        tab={}
        for j,key in enumerate(('context_idx','context_cat','context_type','context_source'),start=1):
            tab[key]=np.where(contexts>=0,arrays[j][token],-1)
        for key,j in [('item',0),('item_idx',1),('cat',2)]: tab[key]=arrays[j][ix]
        ids=np.repeat(rows,2)
        tab['uid']=frame['user_id'].to_numpy()[ids]; tab['ts']=frame['timestamp'].to_numpy()[ids]
        tab['feed']=frame['feed_id'].to_numpy()[ids]; tab['depth']=ix-offsets[ids]
        tab['sim']=np.repeat(sim[rows],2)
        # Reread a stratified sample independently from original lists, including repeated IDs and hole indices.
        for row in rows[:2]:
            r=frame.row(int(row),named=True)
            ti=target[row]-offsets[row]
            for side,d in enumerate(ti):
                assert r[H[3]][d]==r[H[4]][d]==1 and r[H[0]].count(r[H[0]][d])==1
                visited=set(); past=[]
                for v in range(d+1,len(r[H[0]])):
                    item=r[H[0]][v]
                    if item and item not in visited:
                        visited.add(item);past.append(v)
                    if len(past)==16: break
                actual=ctx[row,side];assert np.array_equal(past,actual[actual>=0]-offsets[row])
                replay.append(len(past))
        output.append(tab)
        if (ordinal+1)%32==0: print('Scanned',ordinal+1,flush=True)
    data={k:np.concatenate([o[k] for o in output]) for k in output[0]}
    a=np.arange(0,len(data['uid']),2,dtype='i4');b=a+1;held=data['ts'][a]>=CUT
    assert np.array_equal(data['uid'][a],data['uid'][b]) and np.unique(data['uid'][a]).size==len(a)
    assert np.array_equal(data['cat'][a],data['cat'][b]) and (data['depth'][a]<data['depth'][b]).all()
    assert (data['context_idx'].reshape(-1,32)!=data['item_idx'][a,None]).all()
    assert (data['context_idx'].reshape(-1,32)!=data['item_idx'][b,None]).all()
    data.update(a=a,b=b,held=held)
    write(WORK/'train.npz',data)
    audit.update(pairs=len(a),fit=int((~held).sum()),held=int(held.sum()),independent_contexts=len(replay),
                 checked_context_events=sum(replay),target_cosine_quantiles=np.quantile(data['sim'][a],[.1,.5,.9]).tolist(),
                 raw_event_gap_quantiles=np.quantile(data['depth'][b]-data['depth'][a],[.1,.5,.9]).tolist())
    (HERE/'sample.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)


if __name__=='__main__': main()
