"""Chronological sentinels for an unlabeled donor bridge from train or earlier val snapshots."""
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from ..data import FILES,KEY,ID,HIST
from ..release.features import VAL,OUT,atomic
from ...choice_expert.evaluate import FIT_END

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-exact-bridge')
HIST_CAT='history__category_id'


def metadata(paths):
    return (pl.scan_parquet(paths).select(KEY,'user_id','timestamp',pl.col(HIST).list.len().alias('nh'),
             pl.col(ID).list.len().alias('n'),pl.col(HIST_CAT).list.first().fill_null(-1).alias('cat')).collect())


def strata(meta):
    h,n,c,t=(meta[k].to_numpy().astype('i8') for k in ['nh','n','cat','timestamp'])
    hh=np.digitize(h,[0,8,32,96,192,255,256],right=True)
    nn=np.digitize(n,[23,50,119,200])
    clock=(t%86400)//21600
    return hh,nn,clock,c


def train_bank(vm):
    # Profile target is known at the *end* of OOF; neither reported future wave enters the bank design.
    ref=vm.filter((pl.col('timestamp')<=FIT_END)&(pl.col('user_id')>0))
    t0=int(vm['timestamp'].min());left=t0-5*86400;right=t0-2*86400
    tm=metadata(FILES).filter((pl.col('timestamp')>=left)&(pl.col('timestamp')<=right)&(pl.col('user_id')>0))
    # One prior snapshot per buyer; deterministic fixed hash breaks the tie of quantized endpoints.
    tm=(tm.with_columns(pl.col(KEY).hash(seed=62189).alias('hash'))
          .sort('user_id','timestamp','hash',descending=[False,True,False]).unique('user_id',keep='first',maintain_order=True)
          .sort('hash'))
    r=strata(ref);u=strata(tm)
    def encode(v,depth):
        h,n,clock,c=v
        return {4:(((h*8+n)*4+clock)*256+c+1),3:((h*8+n)*4+clock),2:h*8+n,1:h,0:np.zeros(len(h),'i8')}[depth]
    quota=np.repeat(np.arange(len(ref)),2)
    free=np.ones(len(tm),bool);used=[];stages={}
    for depth in [4,3,2,1,0]:
        need=encode(r,depth)[quota];avail=encode(u,depth)
        am=np.flatnonzero(free)
        am=am[np.argsort(avail[am],kind='stable')]
        sorted_available=avail[am]
        order=np.argsort(need,kind='stable');wanted=quota[order];gr=need[order]
        misses=[]
        for a in np.split(np.arange(len(wanted)),np.flatnonzero(np.diff(gr))+1):
            if not len(a):continue
            lo=np.searchsorted(sorted_available,gr[a[0]],side='left')
            hi=np.searchsorted(sorted_available,gr[a[0]],side='right')
            k=min(hi-lo,len(a));picks=am[lo:lo+k]
            used.extend(picks);free[picks]=False
            if k<len(a):misses.extend(wanted[a[k:]])
        stages[str(depth)]=len(quota)-len(misses);quota=np.asarray(misses,'i4')
        if not len(quota):break
    assert not len(quota) and len(used)==len(ref)*2
    donor=tm[np.array(used)].sort(KEY)
    known=donor[KEY].implode()
    hist=pl.scan_parquet(FILES).select(KEY,HIST).filter(pl.col(KEY).is_in(known)).collect()
    result=donor.join(hist,on=KEY,validate='1:1',maintain_order='left')
    def profiles(a):
        return {'snapshots':len(a),'unique_known':a['user_id'].n_unique(),'mean_history':float(a['nh'].mean()),
                'mean_feed':float(a['n'].mean()),'min_ts':int(a['timestamp'].min()),'max_ts':int(a['timestamp'].max())}
    stats={'reference_profile':profiles(ref),'synthetic_donors':profiles(donor),'hr_cat_size_coverage':stages,
           'synthetic_window_min':left,'synthetic_window_max':right,'eligible_buyers':len(tm)}
    return result,stats


def substitute(vm):
    # Maintain only completed timestamp blocks, so even tied donor snapshots never leak into a query.
    h,n,_,c=strata(vm)
    uid=vm['user_id'].to_numpy();t=vm['timestamp'].to_numpy();orders=np.argsort(t,kind='stable')
    groups=[(c*8+h)*8+n,c*8+h,h*8+n,h,np.zeros(len(h),'i8')]
    books=[{} for _ in groups];out=np.full(len(t),-1,'i4');match=np.zeros(len(t),'i1')-1
    for block in np.split(orders,np.flatnonzero(np.diff(t[orders]))+1):
        for j in block:
            for k,(g,book) in enumerate(zip(groups,books)):
                ids=book.get(g[j],[])
                for p in reversed(ids):
                    if uid[p]!=uid[j]:
                        out[j]=p;match[j]=k;break
                if out[j]>=0:break
        for j in block:
            if uid[j]<=0:continue
            for g,book in zip(groups,books):
                key=g[j];ids=book.setdefault(key,[])
                if len(ids)>2:ids.pop(0)
                ids.append(j)
    ok=out>=0
    assert np.all(t[out[ok]]<t[ok]) and np.all(uid[out[ok]]!=uid[ok])
    return out,{'covered':int(ok.sum()),'match_level_counts':np.bincount(match[ok]).tolist()}


def stage_bank(table,name,query,meta,control,binary):
    path=WORK/name;path.mkdir(exist_ok=True,parents=True)
    dest=OUT['val'];terms=np.load(dest/'terms.npy')
    table=table.sort(KEY).with_row_index('doc')
    z=(table.select('doc',HIST).explode(HIST).filter(pl.col(HIST)>0).unique(['doc',HIST]))
    raw=z[HIST].to_numpy();p=np.searchsorted(terms,raw)
    keep=(p<len(terms))&(terms[p.clip(max=len(terms)-1)]==raw)
    packed=(p[keep].astype('u8')<<32)|z['doc'].to_numpy()[keep].astype('u8');packed.sort()
    count=np.bincount((packed>>32).astype('i4'),minlength=len(terms))
    # The search executable directly consumes compact arrays with a simple fixed-width wire format.
    source={'doc_uid':table['user_id'].to_numpy(),'doc_ts':table['timestamp'].to_numpy(),'docs':packed.astype('i4'),
            'ptr':np.r_[0,count.cumsum(dtype='i8')].astype('i8'),'quser':meta['user_id'].to_numpy(),'qtime':meta['timestamp'].to_numpy(),'control':control}
    for k,v in source.items():np.asarray(v,dtype='i8' if k=='ptr' else 'i4').tofile(path/(k+'.bin'))
    for orig,new in [('query_off','qoff'),('query_item','items'),('hist_off','hoff'),('history','history')]:
        if not (WORK/(new+'.bin')).exists():np.load(dest/(orig+'.npy')).tofile(WORK/(new+'.bin'))
    subprocess.run([str(binary),str(WORK),name],check=True)
    out=np.fromfile(path/'flags.bin',dtype='u1').reshape(-1,4)
    assert out.shape==(len(query),4)
    np.save(path/'flags.npy',out)
    return {'known_donor_snapshots':len(table),'distinct_buyers':table['user_id'].n_unique(),'graph_edges_to_valid_items':len(packed),
            'personal_hits':int(out[:,0].sum()),'substituted_hits':int(out[:,1].sum()),'self_removals':int((out[:,2]>out[:,0]).sum()),
            'support_lost_by_strict_time':int((out[:,3]>out[:,0]).sum())}


def main():
    WORK.mkdir(exist_ok=True)
    vm=metadata(str(VAL/'*.parquet')).sort(KEY)
    q=pl.read_parquet(OUT['val']/'witness.parquet',columns=[KEY,ID]);rows=vm['n'].to_numpy()
    assert np.array_equal(q[KEY],np.repeat(vm[KEY],rows))
    raw=pl.read_parquet(str(VAL/'*.parquet'),columns=[KEY,'user_id','timestamp',HIST])
    published=raw.filter(pl.col('user_id')>0)
    fake,control=substitute(vm)
    train,stats=train_bank(vm);print('synthetic bank',stats,flush=True)
    binary=WORK/'bridge-search'
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'search.cpp'),'-o',str(binary)],check=True)
    for k,frame in [('standin',train),('expanding',published)]:
        stats[k]=stage_bank(frame,k,q,vm,fake,binary);print(k,stats[k],flush=True)
    stats['control']=control
    (HERE/'donors.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':main()
