"""A random item panel from every source shard; nearest and distant rivals use the whole displayed candidate set."""
import argparse
from ctypes import CDLL,c_int,c_void_p
from pathlib import Path
import json,subprocess
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from ..market.graph import RAW_VAL,RAW_TRAIN,embeddings
from ..prospective_choices.stage import WORK as STAGE

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-within-item-competition-v2');CUT=1789430400
FIELDS=[f'f{k}' for k in range(1,6)]
PANEL=['utility','buyer_cos','recent_cos','log_category_n','global_mean','global_max','mean_similarity','nearest_cos',*[f'{s}{k}' for s in ['logn','mean','max','above'] for k in range(4)]]

def hashed(x):
    # Avalanche low bits so this panel remains independent of item ID assignment and outcome.
    z=np.asarray(x,dtype='u4');z=z^(z>>16);z=z*np.uint32(0x7feb352d);z=z^(z>>15);z=z*np.uint32(0x846ca68b);return z^(z>>16)


def flat(d,k,typ):return np.ascontiguousarray(d[k].explode().to_numpy(),dtype=typ)

def arrays(frame):
    n=frame['item_id'].list.len().to_numpy().astype('i4');u=flat(frame,'user_embedding','i1').reshape(-1,128)
    iv=flat(frame,'item_id__embedding_idx','i4');item=flat(frame,'item_id','i4');cat=flat(frame,'category_id','i1')
    f=np.ascontiguousarray(np.column_stack([flat(frame,c,'f4') for c in FIELDS]));np.nan_to_num(f,copy=False)
    return n,u,iv,item,cat,f


def strength(files,table,val):
    stacks=[];labels=[]
    later_buyers=(pl.scan_parquet(files).select('timestamp','user_id').filter((pl.col('timestamp')>=CUT)&(pl.col('user_id')>0)).select('user_id').unique().collect())['user_id']
    banned=pl.concat([later_buyers,val]).unique();times=[]
    for path in files[::32]:
        df=(pl.scan_parquet(path).select('user_id','timestamp','user_embedding','item_id','item_id__embedding_idx','category_id','target','pos',*FIELDS).filter((pl.col('timestamp')<CUT)&(pl.col('user_id')>0)&~pl.col('user_id').is_in(banned.implode())).collect())
        n,u,iv,items,cat,f=arrays(df);j=np.flatnonzero((hashed(items)%16==15)&(iv>=0)&(flat(df,'pos','i2')<50));row=np.repeat(np.arange(len(df)),n)[j];uv=u[row].astype('f4');v=table[iv[j]].astype('f4');cos=(uv*v).sum(1)/(np.linalg.norm(uv,axis=1)*np.linalg.norm(v,axis=1)).clip(1)
        times.append(df['timestamp'].max());stacks.append(np.column_stack([np.ones(len(j)),f[j],cos]));labels.append(flat(df,'target','i1')[j])
    x=np.vstack(stacks);y=np.concatenate(labels)
    def loss(beta):
        eta=x@beta;grad=x.T@(expit(eta)-y)/len(y);grad[1:]+=.0001*beta[1:]
        return (np.logaddexp(0,eta)-y*eta).mean()+.00005*(beta[1:]**2).sum(),grad
    fit=minimize(loss,np.array([-3.,0,0,0,0,0,1.]),jac=True,method='L-BFGS-B',options={'maxiter':150,'gtol':1e-8});assert fit.success
    (HERE/'strength.json').write_text(json.dumps(dict(cut=CUT,max_source_timestamp=max(times),disjoint_late_buyers=True,rows=len(y),positives=int(y.sum()),coef=fit.x.tolist(),fields=['intercept',*FIELDS,'buyer_cos']),indent=2)+'\n');return fit.x


def run(fileno,train):
    WORK.mkdir(exist_ok=True);outdir=WORK/('source' if train else 'val');outdir.mkdir(exist_ok=True)
    so=WORK/'context.so';code=HERE/'context.cpp'
    if not so.exists() or so.stat().st_mtime<code.stat().st_mtime:subprocess.run(['g++','-O3','-march=native','-fopenmp','-shared','-fPIC',str(code),'-o',str(so)],check=True)
    lib=CDLL(str(so));lib.measure.argtypes=[c_int]+[c_void_p]*12;lib.measure.restype=None
    files=sorted(json.loads((STAGE/'inventory.json').read_text()).values());val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('user_id').filter(pl.col('user_id')>0).unique().collect()['user_id']
    coef_file=HERE/'strength.json';coef=np.array(json.loads(coef_file.read_text())['coef']) if coef_file.exists() and json.loads(coef_file.read_text()).get('cut')==CUT else strength(files,embeddings(RAW_TRAIN),val)
    table=embeddings(RAW_TRAIN if train else RAW_VAL)
    if not train:files=sorted((RAW_VAL/'impressions').glob('*.parquet'))
    for z,path in enumerate(files):
        if z%fileno[1]!=fileno[0]:continue
        out=outdir/f'{z:03}.parquet'
        if out.exists():continue
        q=pl.scan_parquet(path)
        if train:q=q.filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(val.implode()))
        cols=['feed_id','user_id','timestamp','target','user_embedding','item_id','category_id','item_id__embedding_idx','history__item_id__embedding_idx',*FIELDS]
        if train:cols.append('pos')
        d=q.select(cols).collect();n,u,iv,item,cat,f=arrays(d);row=np.repeat(np.arange(len(d),dtype='i4'),n);off=np.r_[0,np.cumsum(n)].astype('i4');pos=flat(d,'pos','i2') if train else np.zeros(len(row),'i2')
        use=((hashed(item)%16==0)&(pos<50)&(item>0)&(iv>=0)) if train else np.ones(len(row),bool)
        j=np.flatnonzero(use);outrow=np.full(len(item),-1,'i4');outrow[j]=np.arange(len(j));nf=np.bincount(row[j],minlength=len(n)).astype('i4');hist=np.column_stack([d['history__item_id__embedding_idx'].list.get(k,null_on_oob=True).fill_null(-1).to_numpy() for k in range(6)]).astype('i4')
        result=np.empty((len(j),24),'f4');args=[off,nf,outrow,item,iv,cat,u,hist,f,table,coef,result];assert all(x.flags['C_CONTIGUOUS'] for x in args)
        lib.measure(len(d),*(v.ctypes.data for v in args))
        data={k:d[k].to_numpy()[row[j]] for k in ['feed_id','user_id','timestamp']};data.update(item_id=item[j],target=flat(d,'target','i1')[j],category=cat[j],size=n[row[j]],pos=pos[j]);data.update({k:f[j,kj] for kj,k in enumerate(FIELDS)});data.update({k:result[:,kj] for kj,k in enumerate(PANEL)})
        pl.DataFrame(data).write_parquet(out)
        if (z+1)%64==0:print('wrote',z+1,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--val',action='store_true');p.add_argument('--chunk',type=int,nargs=2,default=[0,1]);a=p.parse_args();run(a.chunk,not a.val)
