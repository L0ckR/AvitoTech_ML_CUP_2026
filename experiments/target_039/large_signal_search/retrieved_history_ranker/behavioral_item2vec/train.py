"""Fit two passes of exact-ID negative-sampling CBOW on strictly upstream train buyers."""
import ctypes
import json
import resource
import time
import numpy as np
from . import data as ds
from ..id_residual_pilot import run as source


def learner():
    fn=getattr(ds.library('model'),'pass')
    fn.argtypes=[ds.INT,ds.INT]+[ds.PTR]*6+[ds.INT]+[ds.PTR]*3+[ds.INT]+[ds.PTR]*5+[ds.INT,ctypes.c_float]+[ds.PTR]*4
    fn.restype=ds.INT
    return fn


def prepare():
    with np.load(ds.WORK/'vocab.npz') as v:
        ids=v['ids'];freq=np.r_[np.uint32(0),v['counts']]
    n=len(freq)
    mapping=np.zeros(ds.UNIVERSE,'i4');mapping[ids]=np.arange(1,n,dtype='i4')
    out=np.zeros((n,ds.DIM),dtype='f4')
    inp=np.empty_like(out)
    rng=np.random.default_rng(ds.SEED)
    for lo in range(0,n,32768):
        hi=min(n,lo+32768)
        inp[lo:hi]=rng.uniform(-.20,.20,(hi-lo,ds.DIM))
    inp[0]=0
    bias=np.zeros(n,'f4')
    topic=np.full(n,-1,'i4')
    cdf=(freq.astype('f8')**.75).cumsum()
    noise=np.searchsorted(cdf,((np.arange(1<<21)+.5)/(1<<21))*cdf[-1]).astype('i4')
    assert noise.min()>0 and noise.max()<n
    return ids,freq,mapping,inp,out,bias,topic,noise


def main():
    start=time.monotonic()
    info=source.read(ds.WORK/'vocab.json')
    assert info['vocab_sha256']==source.digest(ds.WORK/'vocab.npz') and info['protocol_sha256']==source.digest(ds.HERE/'protocol.md')
    meta=ds.donors()
    ids,freq,mapping,inp,out,bias,topic,noise=prepare()
    book=source.book('train')
    fn=learner()
    state=np.array([ds.SEED],'u8')
    totals=[]
    audits=[]
    sham=None
    labels=source.arr
    metrics=np.zeros(5,'f8')
    for mode in (1,2,3):
        order=np.arange(512)
        if mode==2:order=np.random.default_rng(ds.SEED+1).permutation(order)
        stats=np.zeros(6,'i8')
        for j,k in enumerate(order):
            a=ds.shard(meta,int(k),2 if mode==3 else 1)
            lr=.07-(.07-.025)*((mode-1)*512+j)/1023
            idx=labels('train',k,'hidx') if mode==1 else None
            cat=labels('train',k,'hcat') if mode==1 else None
            rc=fn(mode,len(a[0]),*map(ds.addr,a),ds.addr(mapping),len(mapping),ds.addr(idx),ds.addr(cat),
                  ds.addr(book),len(book),*map(ds.addr,(topic,inp,out,bias,noise)),len(noise),lr,
                  *map(ds.addr,(state,stats,sham,metrics)))
            if rc:raise ValueError((mode,k,rc))
            if (j+1)%32==0:
                progress=dict(pass_number=mode,parts=j+1,lr=lr,eligible=int(stats[3]),updates=int(stats[4]),
                    elapsed_s=round(time.monotonic()-start,2),peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                source.atomic_json(ds.WORK/'progress.json',progress)
                print(progress,flush=True)
        if stats[0]!=info['held_buyers' if mode==3 else 'fit_buyers']:
            raise ValueError('Missing source customers')
        totals.append(stats.tolist())
        if mode==1:
            assert stats[4]>5_000_000
            np.save(ds.WORK/'topic.npy',topic)
            # Drop the semantic codebook mapping before the remaining passes.
            del book
            book=np.empty(0,'i2')
        if mode==2:
            assert totals[0]==totals[1]
            perm,ok=source.shuffled(freq,topic)
            sham=np.where(ok,perm,0).astype('i4')
            assert ((sham>0)==ok).all()
            for name,values in dict(input=inp,output=out,bias=bias,sham=sham).items():
                if not np.isfinite(values).all():raise ValueError(name)
                np.save(ds.WORK/(name+'.npy'),values)
    assert metrics[0]==totals[2][4] and 0<metrics[3]<=metrics[0]
    held=dict(events=int(metrics[0]),pair_auc_noise=metrics[1]/(5*metrics[0]),mrr_six=metrics[2]/metrics[0],
              paired_topic_events=int(metrics[3]),pair_auc_same_topic_freq_target=metrics[4]/metrics[3])
    files={name:source.digest(ds.WORK/(name+'.npy')) for name in ('input','output','bias','sham','topic')}
    report=info|dict(stats_names=['buyers','events','fresh_in_vocab','with_vocab_context','evaluated_or_trained','context_tokens'],
                     per_pass=totals,held=held,shufflable_ids=int((sham>0).sum()),ambiguous_topic_ids=int((topic==-2).sum()),
                     output_files=files,wall_s=time.monotonic()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    source.atomic_json(ds.HERE/'fit.json',report)
    print('held',held,flush=True)


if __name__=='__main__':
    main()
