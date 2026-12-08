"""Extract actually shown active-vs-returned category choices from all original category histories."""
import ctypes,json,os,subprocess
from pathlib import Path

import numpy as np
import polars as pl

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-buyer-episode-transfer')
ROOT=Path('/tmp/avito-sequential-transducer')
PACK=Path('/tmp/avito-forecast-state-full/val.npz')
ARCHIVE=Path('/tmp/avito-metric-policy/data.npz')
CUTOFF=1789603200
COLS=('active_cat','run_count','current_run_length','history_length','size','active_offered','return_offered','active_slot','return_slot','return_cat','chosen_mode','position_gap','rotation_sign')


def save(n,d):
    tmp=HERE/(n+'.partial');tmp.write_text(json.dumps(d,indent=2)+'\n');os.replace(tmp,HERE/(n+'.json'))


def process(dll,d,hist,hoff,train):
    off=np.asarray(d['off'],'i4');n=len(off)-1
    m=np.zeros((n,13),'i4');x=np.zeros((n,6),'f4');g=np.zeros(int(off[-1]),'i1')
    arrays=[off,hoff,hist,d['feed'],d['item'],d['cat'],d['pos'],d['target'],d['raw'],m,x,g]
    assert [v.dtype.name for v in arrays]==['int32','int32','int8','int32','int32','int8','int16','int8','float32','int32','float32','int8']
    dll.process(n,int(train),*[np.ascontiguousarray(v).ctypes.data if v.flags['C_CONTIGUOUS'] else _fail() for v in arrays])
    return m,x,g


def _fail():raise ValueError('expected contiguous input')


def main():
    WORK.mkdir(exist_ok=True);so=WORK/'stage.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-fopenmp',str(HERE/'stage.cpp'),'-o',str(so)],check=True)
    dll=ctypes.CDLL(str(so));dll.process.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*12
    source={int(k.split('-')[1]):v for k,v in json.loads(Path('/tmp/avito-prospective-choices/inventory.json').read_text()).items()}
    buckets={k:[] for k in ('feed','uid','ts','meta','x')}
    for part in range(512):
        p=ROOT/'train'/f'{part:03d}'
        def load(k):return np.load(p/(k+'.npy'),mmap_mode='r')
        raw=pl.read_parquet(source[part],columns=['feed_id','history__category_id'])
        feed=load('feed');np.testing.assert_array_equal(raw['feed_id'],feed)
        hc=raw['history__category_id'];lens=hc.list.len().to_numpy()
        hist=hc.list.explode(keep_nulls=False,empty_as_null=False).to_numpy().astype('i1')
        ho=np.r_[np.int32(0),np.cumsum(lens,dtype='i4')]
        assert ho[-1]==len(hist) and lens.max()<=256
        d=dict(feed=feed,item=load('iid'),cat=load('cat'),pos=load('pos'),target=load('target'),raw=load('x'),off=load('offset'))
        m,x,g=process(dll,d,hist,ho,True)
        for key,val in [('feed',feed),('uid',load('uid')),('ts',load('timestamp')),('meta',m),('x',x)]:buckets[key].append(np.asarray(val).copy())
        if (part+1)%64==0:print('shards',part+1,flush=True)
    arrays={k:np.concatenate(v) for k,v in buckets.items()};np.savez(WORK/'source.npz',**arrays)
    with np.load(PACK) as z:
        d={k:np.ascontiguousarray(z[k]) for k in ('feed','uid','ts','item','cat','target','raw')}
        d['off']=z['offset']
        d['pos']=np.full(len(d['item']),-1,'i2')
        hc=z['hcat'];lens=z['hist_n'];ho=np.r_[np.int32(0),np.cumsum(lens,dtype='i4')]
        h=hc[np.arange(hc.shape[1])[None,:]<lens[:,None]].astype('i1')
        m,x,g=process(dll,d,h,ho,False)
    f=np.repeat(d['feed'],np.diff(d['off']));order=np.lexsort((d['item'],f))
    with np.load(ARCHIVE) as arc:
        for k,v in [('f',f),('i',d['item']),('y',d['target'])]:np.testing.assert_array_equal(arc[k],v[order])
    np.savez(WORK/'val.npz',feed=d['feed'],uid=d['uid'],ts=d['ts'],meta=m,x=x,g=g[order])
    mm=arrays['meta'];save('stage',dict(columns=COLS,source_slates=len(mm),source_known=int((arrays['uid']>0).sum()),source_competing=int(((mm[:,5]>0)&(mm[:,6]>0)).sum()),
                    source_revealed=int((mm[:,7]>=0).sum()),official_slates=len(m),official_competing=int(((m[:,5]>0)&(m[:,6]>0)).sum()),official_diagnostic_revealed=int((m[:,7]>=0).sum())))


if __name__=='__main__':main()
