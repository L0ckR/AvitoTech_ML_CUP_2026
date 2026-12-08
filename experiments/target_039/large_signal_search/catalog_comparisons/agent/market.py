"""Independent earlier-buyer outcomes given a close or a matched distant competitor."""
import ctypes
import json
import subprocess
import numpy as np
from ...sequential_transducer.data import ROOT,vectors
from ...audience_likelihood.stage import BANK
from .stage import WORK,HERE,ar


def build():
    WORK.mkdir(exist_ok=True)
    so=WORK/'market.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared','-fopenmp',str(HERE/'market.cpp'),'-o',str(so)],check=True)
    fn=ctypes.CDLL(str(so)).market;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*9;fn.restype=None
    donor=ar(BANK,'source-feed');uid=ar(BANK,'source-uid');time=ar(BANK,'source-timestamp')
    assert len(donor)==len(np.unique(uid)) and uid.min()>0
    official=np.unique(np.concatenate([ar(p,'uid') for z in ('val','test') for p in (ROOT/z).glob('[0-9][0-9][0-9]')]))
    assert not len(np.intersect1d(uid,official)) and time.max()<min(ar(p,'timestamp').min() for p in (ROOT/'val').glob('[0-9][0-9][0-9]'))
    lut=np.full(donor.max()+1,-1,'i4');lut[donor]=np.arange(len(donor),dtype='i4')
    vec=vectors('train');blocks=[]
    for pn,p in enumerate(sorted((ROOT/'train').glob('[0-9][0-9][0-9]'))):
        feed=ar(p,'feed');docs=lut[np.minimum(feed,len(lut)-1)];docs[feed>=len(lut)]=-1
        inbank=docs>=0
        assert np.array_equal(uid[docs[inbank]],ar(p,'uid')[inbank])
        out=np.full((len(feed),2,8),-1,'i4')
        args=[ar(p,'offset').astype('i4'),docs,ar(p,'iid'),ar(p,'idx'),ar(p,'cat'),
              ar(p,'target').astype('u1'),ar(p,'pos').astype('i4'),vec,out]
        assert args[0][-1]==len(args[2])
        fn(len(feed),*[ctypes.c_void_p(x.ctypes.data) for x in args])
        row,side=np.where(out[:,:,0]>=0)
        blocks.append(np.column_stack((out[row,side],side)).astype('i4'))
        if pn%128==127:print('shards',pn+1,'matched',sum(map(len,blocks)),flush=True)
    rows=np.concatenate(blocks);np.save(WORK/'market.npy',rows)
    print('matches',len(rows),len(np.unique(rows[:,7])),flush=True)

def bank(rows,terms,select=None):
    r=rows if select is None else rows[select]
    ix=np.searchsorted(terms,r[:,:3]).clip(0,len(terms)-1)
    counts=np.zeros((len(terms),2,3),'i4')
    for k in range(3):
        keep=terms[ix[:,k]]==r[:,k]
        np.add.at(counts,(ix[keep,k],r[keep,8],k),1)
    return counts

def probability(counts):
    win,close,far=[counts[:,:,j] for j in range(3)]
    # Equal weights for the cases where the positive preceded or followed the negative.
    cp=(win+4.)/(win+close+8.)-.5;dp=(win+4.)/(win+far+8.)-.5
    return np.column_stack((cp.mean(1),dp.mean(1)))

def measure():
    r=ar(WORK,'market');ts=ar(BANK,'source-timestamp')[r[:,7]]
    assert np.max(np.abs(r[:,3]-r[:,4]))<=3
    assert not np.any(r[:,:3].min(1)<=0)
    terms=np.unique(r[:,:3]);cut=np.median(ts)
    train=ts<=cut;hold=~train
    assert not len(np.intersect1d(r[train,7],r[hold,7]))
    score=probability(bank(r,terms,train));idx=np.searchsorted(terms,r[hold,:3]);n=len(idx)
    def evaluate(j,select):
        d=score[idx[select,0],:]-score[idx[select,j],:]
        def metric(v):return float(((v>0)+.5*(v==0)).mean())
        return dict(triples=int(select.sum()),pair_accuracy=dict(close=metric(d[:,0]),far=metric(d[:,1]),specialty=metric(d[:,0]-d[:,1])),
                    both_rows_have_differential_signal=int(((score[idx[select,0],0]!=score[idx[select,0],1])&(score[idx[select,j],0]!=score[idx[select,j],1])).sum()))
    report=dict(triples=len(r),unique_source_buyers=len(np.unique(r[:,7])),distinct_ids=len(terms),
       median_position_gaps=np.median(r[:,3:5],axis=0).tolist(),same_absolute_gap=int((r[:,3]==r[:,4]).sum()),
       on_source_earlier_train=int(train.sum()),source_time_cut=int(cut),source_hold=int(hold.sum()),max_source_time=int(ts.max()),
       source_evaluation={key:evaluate(j,np.ones(n,bool)) for j,key in [(1,'winner_vs_close'),(2,'winner_vs_far')]})
    (HERE/'market.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
if __name__=='__main__':build();measure()
