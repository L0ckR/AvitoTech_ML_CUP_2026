"""Evaluate the frozen release with donor cutoffs shifted four days toward the past."""
import json
from pathlib import Path
import subprocess
import numpy as np
import polars as pl
from .data import HERE,WORK,features,DONOR_END
from .release import apply
from ..data import FILES,KEY,ID,HIST,SHARED
from ...cross_category_audience.evaluate import combine
from ...choice_expert.evaluate import FIT_END,TUNE_END,ranked_metrics,official_scorer,components
from ...organic_choices.evaluate import baselines

SHIFT=4*86400
NAMES=('old','recent')

def stage():
    core=features.OUT['val']
    terms=np.load(core/'terms.npy')
    query,c,h,n,nh=features.raw(features.VAL)
    old=pl.read_parquet(SHARED/'donors.parquet').sort('doc')
    end=DONOR_END-SHIFT
    val_users=query.filter(pl.col('user_id')>0)['user_id'].unique()
    recent=(pl.scan_parquet(FILES).select(KEY,'user_id','timestamp')
            .filter((pl.col('timestamp')>=end)&(pl.col('timestamp')<end+3*86400)&(pl.col('user_id')>0)&~pl.col('user_id').is_in(val_users.implode()))
            .collect().sort('user_id','timestamp',KEY,descending=[False,True,False]).unique('user_id',keep='first',maintain_order=True).sort(KEY))
    lookup=np.full(max(112_000_000,terms[-1]+1),-1,'i4');lookup[terms]=np.arange(len(terms),dtype='i4')
    key=recent[KEY].to_numpy();pieces=[]
    for p in FILES:
        z=pl.read_parquet(p,columns=[KEY,HIST])
        f=z[KEY].to_numpy();ix=np.searchsorted(key,f);use=key[ix.clip(max=len(key)-1)]==f
        v=(z.with_columns(pl.Series('doc',ix.astype('i4'))).filter(pl.Series(use)).select('doc',HIST).explode(HIST)
             .filter((pl.col(HIST)>0)&(pl.col(HIST)<len(lookup))))
        term=lookup[v[HIST].to_numpy()];d=v['doc'].to_numpy();sel=term>=0
        pieces.append(np.unique((term[sel].astype('u8')<<32)|d[sel].astype('u8')))
    packed=np.concatenate(pieces);packed.sort();degree=np.bincount((packed>>32).astype('i4'),minlength=len(terms))
    older=(old['timestamp'].to_numpy()<end)
    print('lag bank old/new snapshots',int(older.sum()),len(recent),flush=True)
    assert (old.filter(pl.Series(older))['timestamp'].max()<recent['timestamp'].min() and recent['timestamp'].max()<query['timestamp'].min())
    orig_ptr=np.load(core/'indptr.npy',mmap_mode='r');orig_doc=np.load(core/'docs.npy',mmap_mode='r')
    good=older[orig_doc];cumulative=np.r_[0,good.cumsum(dtype='i8')]
    bits=[];info={}
    for k,n_docs,ptr,docs,end_ts in [('old',len(old),cumulative[orig_ptr],orig_doc[good],int(old['timestamp'].to_numpy()[older].max())),
                 ('recent',len(recent),np.r_[0,degree.cumsum(dtype='i8')],packed.astype('i4'),int(recent['timestamp'].max()))]:
        dest=WORK/('lag-'+k);dest.mkdir(exist_ok=True)
        for slug in ['hist_off','history','query_off','query_item','excluded_doc']:
            if not (dest/(slug+'.npy')).exists():(dest/(slug+'.npy')).symlink_to(core/(slug+'.npy'))
        # All known validation users were explicitly excluded from both donor rosters.
        assert np.max(np.load(core/'excluded_doc.npy'))<0
        features.atomic(dest/'indptr.npy',ptr);features.atomic(dest/'docs.npy',docs)
        subprocess.run([str(core/'search-exact'),str(dest),str(n_docs)],check=True)
        records=np.fromfile(dest/'flags.bin',dtype='u1').reshape(-1,2)
        assert np.array_equal(records[:,0],records[:,1]) and len(records)==len(c)
        bits.append(records[:,0].astype(bool))
        info[k]=dict(buyers=int(older.sum()) if k=='old' else len(recent),last_snapshot=end_ts,edges=len(docs))
    info['days_min_to_val']=(int(query['timestamp'].min())-info['recent']['last_snapshot'])/86400.
    return bits,info

def main():
    flags,info=stage()
    raw,fit,_,base,_=baselines()
    f,i,y,t=[raw[k].to_numpy() for k in [KEY,ID,'target','timestamp']]
    weight=json.loads((HERE/'results.json').read_text())['weights']['two_weights']
    frozen=apply(base['choice_release'],*flags,f,weight)
    refit,retrained=combine(base['choice_release'].astype(float),flags,y,fit,f)
    judge=official_scorer();out={}
    for w,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[m],i[m],y[m];st,n=components(ff);nd={}
        for name,values in {**base,'frozen':frozen,'refit':refit}.items():
            nd[name],_=ranked_metrics(values[m],ff,ii,yy)
            np.testing.assert_allclose(nd[name].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=values[m])))['ndcg'],atol=1e-12)
        hit=(flags[0]|flags[1])[m];diff=nd['frozen']-nd['choice_release']
        out[w]=dict(rows=len(ff),feeds=len(st),covered=int(hit.sum()),covered_positives=int(yy[hit].sum()),
                    delta_to_choice=float(diff.mean()),delta_to_public_predecessor=float((nd['frozen']-nd['public_predecessor']).mean()),
                    short_delta=float(diff[n<=50].mean()),wide_delta=float(diff[n>=120].mean()),recalibrated_delta_to_choice=float((nd['refit']-nd['choice_release']).mean()))
    (HERE/'lag.json').write_text(json.dumps(dict(bank=info,waves=out,stressed_fit=retrained),indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main()
