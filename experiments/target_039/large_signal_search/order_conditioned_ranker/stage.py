from pathlib import Path
import ctypes
import json
import subprocess
import numpy as np
import polars as pl
from ..order_mixture.stage import WORK as ORIGINAL
from ..order_mixture.select import HERE as MIX,SEED
from ..choice_expert.evaluate import components, RAW

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-order-conditioned-ranker')
FEAT=Path('/tmp/avito-ml-cup-2026/prep-r01-output/features')
K=['feed_id','target','item_id','pos','timestamp','user_id']
FEATURES=[k for k in pl.read_parquet_schema(next((FEAT/'train').glob('*.parquet'))) if k not in K]
CUTS=[10,20,30,40,50,70,90,119,159,199,249,299]

def roster():
    base=pl.concat([pl.read_parquet(p) for p in sorted(ORIGINAL.glob('[0-9][0-9][0-9].parquet'))])
    oracle=json.loads((MIX/'selection.json').read_text())
    f,n,t,u=[base[k].to_numpy() for k in ('feed_id','size','timestamp','user_id')]
    tr=t<oracle['cut'];rows=np.flatnonzero(~tr&~np.isin(u,u[tr&(u!=0)]))
    rng=np.random.default_rng(SEED);rng.shuffle(rows)
    idkey=np.where(u[rows]>0,u[rows].astype('i8'),-1-f[rows].astype('i8'))
    rows=np.sort(rows[np.unique(idkey,return_index=True)[1]])
    assert len(rows)==oracle['eligible']
    official=pl.scan_parquet(str(RAW/'*.parquet')).select('user_id','timestamp').collect()
    assert t.max()<official['timestamp'].min()
    bad=np.isin(u[rows],official.filter(pl.col('user_id')>0)['user_id'].unique().to_numpy())
    keep=np.zeros(len(f),'i1');keep[tr]=1;keep[rows[~bad]]=2
    report=dict(source_source_files=64,source_classifier_feeds=int(tr.sum()),historical_pool=len(rows),
       excluded_known_eval_buyers=int(bad.sum()),ranker_feeds=int((keep==2).sum()),anonymous_ranker_feeds=int(((keep==2)&(u==0)).sum()))
    (WORK/'roster.json').write_text(json.dumps(report))
    return base.with_columns(pl.Series('role',keep)).filter(pl.col('role')>0).sort('feed_id')

def stage():
    WORK.mkdir(exist_ok=True)
    subprocess.run(['g++','-O3','-shared','-fPIC','-std=c++17',str(HERE/'half_stats.cpp'),'-o',str(WORK/'half.so')],check=True)
    fn=ctypes.CDLL(str(WORK/'half.so')).clean_stats;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*7
    meta=roster();rng=np.random.default_rng(421994)
    for j,path in enumerate(sorted((FEAT/'train').glob('*.parquet'))):
        label=int(path.name.split('-')[1]);out=WORK/f'{label:03}'
        headers=meta.filter(pl.col('shard')==label).sort('feed_id')
        if headers.is_empty():continue
        if out.with_suffix('.meta.parquet').exists():
            prior=pl.read_parquet(out.with_suffix('.meta.parquet')).filter(pl.col('role')==2)
            rng.random(int(prior['size'].sum()-prior['positives'].sum()))
            continue
        selected=headers['feed_id'].implode()
        d=(pl.scan_parquet(path).select(*K,*FEATURES).filter(pl.col('feed_id').is_in(selected))
            .sort('feed_id','pos').collect())
        f=d['feed_id'].to_numpy();st,n=components(f)
        np.testing.assert_array_equal(f[st],headers['feed_id']); np.testing.assert_array_equal(n,headers['size'])
        pos=d['pos'].to_numpy(); assert np.all((np.diff(pos)>0)|(f[1:]!=f[:-1]))
        off=np.r_[st,len(d)].astype('i8')
        arr=np.zeros((len(st),2,2,32),'f4');half=np.empty(len(f),'u1')
        inp=[off,np.ascontiguousarray(f[st],dtype='i4'),np.ascontiguousarray(d['item_id'],dtype='i4'),
             np.ascontiguousarray(d.select('f1','f2','f3','f4','f5','embedding_cosine').to_numpy(),dtype='f4'),
             np.ascontiguousarray(d['category_id'],dtype='i4'),arr,half]
        fn(len(st),*[v.ctypes.data for v in inp]);assert np.isfinite(arr).all()
        np.save(out.with_suffix('.order.npy'),arr)
        y=d['target'].to_numpy();g=np.repeat(np.arange(len(st),dtype='i4'),n)
        np.testing.assert_array_equal((np.add.reduceat(y.astype('i4'),st)>0),np.ones(len(st),bool))
        numpos=np.add.reduceat(y.astype('i4'),st)
        keep=(headers['role'].to_numpy()[g]==2)
        neg=np.flatnonzero(keep&(y==0))
        sort=neg[np.lexsort((rng.random(len(neg)),g[neg]))]; groups=g[sort]
        ss,nn=components(groups)
        ix=np.arange(len(sort))-np.repeat(ss,nn)<20*numpos[groups]
        picked=keep&(y>0);picked[sort[ix]]=True
        gtake=g[picked]
        gid=np.zeros(len(n),'i4');gid[headers['role'].to_numpy()==2]=np.arange((headers['role'].to_numpy()==2).sum())
        counts=np.bincount(g[picked],minlength=len(n)).astype('i4')
        assert np.all(counts[headers['role'].to_numpy()==2]>=1)
        dom=d.group_by('feed_id').agg(pl.col('category_id').mode().min().alias('dom')).sort('feed_id')
        assert dom['feed_id'].equals(headers['feed_id'])
        a=d.select(FEATURES).filter(picked).to_numpy(order='c').astype('f4')
        np.save(out.with_suffix('.x.npy'),a)
        np.savez(out.with_suffix('.examples.npz'),g=gid[gtake],side=half[picked],y=y[picked])
        h=headers.with_columns(pl.Series('dom',dom['dom']),pl.Series('positives',numpos),
            pl.Series('nrows',counts))
        h.write_parquet(out.with_suffix('.meta.parquet'))
        if (j+1)%8==0: print('staged',j+1,len(d),len(a),flush=True)
    print('complete dataset stage',flush=True)

if __name__=='__main__':stage()
