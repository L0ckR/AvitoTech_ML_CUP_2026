"""Independent raw-slate numeric percentiles and item-history bank readout."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ....supervised_item_identity.trajectory_choice.data import STAGE,load,catalog
from ....supervised_item_identity.crossed_context.evaluate import save
from ....target_guided_updates.evaluate import digest

HERE=Path(__file__).resolve().parent
P=Path('/tmp/avito-supervised-item-identity')
B=Path('/tmp/avito-revealed-anchor-choice')
W=B/'attributes'
K=['f1','f2','f3','f4','f5']


def get(path,k):
    return np.load(path/f'{k}.npy',mmap_mode='r')


def phi(x,pct):
    r=np.array(x,dtype='f8')-.5;p=np.array(pct,dtype='f8')-.5
    return np.concatenate([r,p,r**2,p**2],axis=-1)


def actual_phi(x,at):
    v=x[at]
    # Count strictly smaller and equal values in the full raw slate (average 1-based tied rank).
    pct=((x<v).sum(axis=0)+(.5+.5*(x==v).sum(axis=0)))/len(x)
    pct=np.where(np.isfinite(v),pct,0.)
    return phi(v,pct),int(np.count_nonzero((x==v).sum(axis=0)>1))


def source_numeric(rng):
    d=np.load(B/'donor-rows.npy');ctx=get(P,'ctx')[d]
    f=get(P,'feed')[ctx]
    assert len(np.unique(f))==len(d) and len(np.unique(get(P,'uid')[ctx]))==len(d)
    train={int(Path(p).name.split('-')[1]):p for p in json.loads(Path('/tmp/avito-prospective-choices/inventory.json').read_text()).values()}
    folders,part,_=catalog('train')
    buckets=part[f];sample=[]
    for shard in rng.choice(len(folders),16,replace=False):
        sample.extend(rng.choice(np.flatnonzero(buckets==shard),8,replace=False))
    sample=np.asarray(sample)
    with np.load(W/'pair-data.npz') as a:
        p0=a['phi0'][sample];p1=a['phi1'][sample];cat=a['c'][sample]
    roles=[(get(P,'pos')[d[sample]],get(P,'ipos')[d[sample]],p0,1),
           (get(P,'neg')[d[sample]],get(P,'ineg')[d[sample]],p1,0)]
    frames={}
    for shard in np.unique(buckets[sample]):
        wanted=f[sample][buckets[sample]==shard]
        path=train[int(folders[shard].name)]
        rows=(pl.scan_parquet(path).select('feed_id','user_id','item_id','category_id','pos','target',*K)
              .filter(pl.col('feed_id').is_in(wanted.tolist())).collect())
        assert len(rows)==len(wanted)
        frames.update({r['feed_id']:r for r in rows.iter_rows(named=True)})
    maxerr=0.;ties=0
    for k,idx in enumerate(sample):
        raw=frames[int(f[idx])]
        assert raw['user_id']==get(P,'uid')[ctx[idx]]
        x=np.array([raw[n] for n in K],dtype='f8').T
        for ids,pp,truth,label in roles:
            j=raw['item_id'].index(int(ids[k]))
            assert raw['category_id'][j]==cat[k] and raw['pos'][j]==pp[k] and raw['target'][j]==label
            features,c=actual_phi(x,j)
            maxerr=max(maxerr,float(np.max(abs(features-truth[k]))));ties+=c
    assert maxerr<1e-6
    return dict(pairs=len(sample),candidate_vectors=2*len(sample),distinct_source_shards=len(np.unique(buckets[sample])),
                tied_raw_feature_fields=ties,max_raw_phi_error=maxerr,source_known_buyers=len(d))


def score_replay(rng):
    with np.load(W/'transform.npz') as tab:mean=tab['means'];sd=tab['scale']
    with np.load(W/'index.npz') as tab:anchor=tab['anchor'];perm=tab['perm'];n=tab['count'];cells=tab['cell']
    assert len(np.unique(perm))==len(perm) and np.array_equal(cells, cells[perm])
    true=get(W,'real');flip=get(W,'flip')
    reports={}
    for name in ('val','late-same','late-diff','late-same-near','late-diff-near'):
        z=load(name)
        with np.load(W/f'{name}.npz') as pr:rows=pr['rows'];all_scores=pr['values'];coverage=pr['coverage']
        sample=rng.choice(len(rows),min(256,len(rows)),replace=False)
        for g,mask in enumerate([coverage[:,0]==0,(coverage[:,0]>0)&(coverage[:,1]==0),coverage[:,1]>=1]):
            pool=np.flatnonzero(mask)
            if len(pool):sample=np.unique(np.r_[sample,rng.choice(pool,min(24,len(pool)),replace=False)])
        err=np.zeros((3,2));covered=np.zeros(2,'i4')
        for j in sample:
            r=rows[j];ctx=z['ctx'][r];cat=int(z['cat'][r])
            ids={}  # The first observation supplies the category of a repeated historical listing.
            for a,c in zip(z['history_id'][ctx,:32],z['history_cat'][ctx,:32]):
                if a>0:ids.setdefault(int(a),int(c))
            vec=(phi(z['x'][r],z['rank'][r])-mean[cat])/sd
            rsum=np.zeros((3,2));cov=np.zeros(2,'i4')
            for a,c in ids.items():
                ix=int(np.searchsorted(anchor,a))
                if ix==len(anchor) or anchor[ix]!=a:continue
                cov[0]+=1
                cov[1]+=int(c==cat and n[ix,1]>=2)
                for m,(bank,k) in enumerate([(true,ix),(true,perm[ix]),(flip,ix)]):
                    rsum[m,0]+=np.dot(vec,bank[k,0].astype('f8'))
                    if c==cat:rsum[m,1]+=np.dot(vec,bank[k,1].astype('f8'))
            rsum[:,0]/=max(1,len(ids))
            rsum[:,1]/=4+sum(v==cat for v in ids.values())
            np.testing.assert_array_equal(coverage[j],cov)
            err=np.maximum(err,np.abs(rsum-all_scores[j]))
            covered+=(cov>0)
        assert err.max()<1e-5
        reports[name]=dict(rows_checked=len(sample),with_usable_counts=covered.tolist(),max_abs_error=err.tolist())
    return reports


def late():
    orig=json.loads((HERE/'source.json').read_text());offset=np.array(orig['offset']);scale=np.array(orig['rms'])
    out={}
    for name in ('late-same','late-diff','late-same-near','late-diff-near'):
        z=load(name)
        with np.load(W/f'{name}.npz') as rr:r=rr['rows'];values=rr['values'].astype('f8')
        pos=z['pos'][r].astype(float)
        numeric=phi(z['x'][r],z['rank'][r]).astype('f4')
        x=np.column_stack([numeric,np.log1p(pos),1/np.log2(pos+2),pos/z['size'][r],pos<3,pos<10,pos<30,z['user_cos'][r]])
        # Keep raw chosen vs skipped contrast separate for each real buyer.
        m=(x[0::4]-x[1::4])+(x[2::4]-x[3::4])
        known=m@offset
        dv=((values[0::4]-values[1::4])+(values[2::4]-values[3::4]))/scale
        compare=orig['results'][name]['panels']['all']
        out[name]={}
        for k,index in [('real',0),('permuted',1),('flip',2)]:
            score=known+dv[:,index]@orig['weights'][k]
            acc=float(np.mean((score>0)+.5*(score==0)));loss=float(np.logaddexp(0.,-score).mean())
            truth=compare['offset_models'][k]
            np.testing.assert_allclose([acc,loss],[truth['accuracy'],truth['logloss']],rtol=0,atol=5e-8)
            out[name][k]=dict(pairs=len(score),accuracy=acc,logloss=loss)
    return out


if __name__=='__main__':
    rng=np.random.default_rng(80261)
    out=dict(training_raw=source_numeric(rng),score_replay=score_replay(rng),held_source=late(),
             pair_file_sha256=digest(W/'pair-data.npz'),transformation_sha256=digest(W/'transform.npz'))
    save(HERE/'audit.json',out)
    print(out['training_raw'],{k:v['rows_checked'] for k,v in out['score_replay'].items()},flush=True)
