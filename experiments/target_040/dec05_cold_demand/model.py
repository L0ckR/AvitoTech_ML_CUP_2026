"""Item-disjoint regression and multi-table angular neighborhood residuals with a matched permutation."""
import json
import numpy as np
from scipy.stats import spearmanr
from .features import OUT,CAT,SEED,TABLES,BITS,PROJ,FLAT,load,normalized,bank,age
import polars as pl

BATCH=16384
CATS=54
NREG=24
TARGETS=4

def meta(cat,a,reg,top):
    r=np.searchsorted(top,reg); region=np.where((r<len(top))&(top[np.minimum(r,len(top)-1)]==reg),r,len(top))
    l=np.log1p(a.clip(0,2000))
    ab=np.digitize(l,[.35,1.1,1.8,2.4,3.,3.7,4.4,5.25,6.1]).astype('i4')
    cs=np.eye(CATS,dtype='f4')[cat]
    out=np.column_stack([np.ones(len(cat),'f4'),cs,cs*(l[:,None]/4),
                         np.eye(10,dtype='f4')[ab],np.eye(len(top)+1,dtype='f4')[region]])
    return out,ab

def design(emb,cat,a,reg,top,project):
    b,ab=meta(cat,a,reg,top); z=normalized(emb)@project
    return np.column_stack([b,z,np.maximum(z-.35,0),np.maximum(-z-.35,0),z*(np.log1p(a).clip(0,7)[:,None]/4-1)]).astype('f4'),ab,b.shape[1]

def objective(y,cap):
    return np.column_stack([np.log1p(y),np.minimum(y,cap)]).astype('f4')

def transform(p):
    return np.column_stack([p[:,:4],np.log1p(np.maximum(p[:,4:],0))]).astype('f4')

def fit(x,y):
    # Regularize the intercept too to handle absent conditional columns.
    A=x.T@x/len(x);d=np.maximum(np.diag(A),.001)
    return np.linalg.solve(A+np.diag(d*.012),x.T@y/len(x)).astype('f4')

def hash_codes(emb,cat,planes):
    z=(normalized(emb)@planes).reshape(len(emb),TABLES,BITS)>0
    code=(z@(1<<np.arange(BITS,dtype='i4'))).astype('i4')
    return cat[:,None]*(1<<BITS)+code

def neighbors(code,tables):
    out=np.zeros((len(code),8),'f4')
    weight=np.zeros(len(code),'f4')
    for j in range(TABLES):
        v=tables[j,code[:,j]]
        w=v[:,-1]; out+=v[:,:-1];weight+=w
    return out/(16+weight[:,None])

def learner():
    rng=np.random.default_rng(SEED+1)
    with np.load(OUT/'donors.npz') as f:d=dict(f)
    perm=rng.permutation(len(d['y']));nr=int(.62*len(perm));nn=int(.23*len(perm))
    fitids,nbids,held=np.split(perm,[nr,nr+nn])
    reg=d['region'][fitids]; top=np.sort(np.argsort(np.bincount(reg[reg>=0]))[-NREG:])
    proj=rng.standard_normal((128,PROJ)).astype('f4')
    planes=rng.standard_normal((128,TABLES*BITS)).astype('f4')
    # Split by distinct item. Head and local residual indexes use separate source items.
    x,ab,base=design(d['emb'],d['category'],d['age'],d['region'],top,proj)
    caps=np.maximum(np.quantile(d['y'][fitids],.997,axis=0),1.).astype('f4')
    yy=objective(d['y'],caps)
    weights=fit(x[fitids],yy[fitids])
    basew=fit(x[fitids,:base],yy[fitids])
    pred=transform(x[nbids]@weights)
    err=yy[nbids,:4]-pred[:,:4]
    # Shuffle intent/supply jointly among donors of equal category and age bin.
    strata=d['category'][nbids]*10+ab[nbids]
    order=np.argsort(strata,kind='stable')
    shuffle=np.arange(len(nbids))
    cuts=np.r_[0,np.flatnonzero(np.diff(strata[order]))+1,len(nbids)]
    for l,r in zip(cuts[:-1],cuts[1:]):
        ix=order[l:r];shuffle[ix]=rng.permutation(ix)
    cache=np.column_stack([err,err[shuffle]])
    coding=hash_codes(d['emb'][nbids],d['category'][nbids],planes)
    tables=np.zeros((TABLES,CATS*(1<<BITS),9),'f4')
    for j in range(TABLES):
        ix=coding[:,j]
        tables[j,:,-1]=np.bincount(ix,minlength=len(tables[j]))
        for k in range(8):
            tables[j,:,k]=np.bincount(ix,weights=cache[:,k],minlength=len(tables[j]))
    ph=transform(x[held]@weights)[:,:4]
    pb=transform(x[held,:base]@basew)[:,:4]
    nn=neighbors(hash_codes(d['emb'][held],d['category'][held],planes),tables)
    truth=yy[held,:4]
    def metrics(v):
        return {'rmse':np.sqrt(np.mean((v-truth)**2,axis=0)).tolist(),
                'spearman':[float(spearmanr(v[:,k],truth[:,k]).statistic) for k in range(4)]}
    report={'source_fit_items':len(fitids),'residual_index_items':len(nbids),'held_items':len(held),
            'held_rmse_and_rank':{'meta':metrics(pb),'emb':metrics(ph),'emb_local':metrics(ph+nn[:,:4]),'emb_placebo':metrics(ph+nn[:,4:])},
            'count_cap_at_source_quantile_997':caps.tolist(),'age_boundaries_log_days':[.35,1.1,1.8,2.4,3.,3.7,4.4,5.25,6.1]}
    np.savez(OUT/'model.npz',weights=weights,baseline=basew,top=top,project=proj,planes=planes,tables=tables)
    (OUT/'model.json').write_text(json.dumps(report,indent=2)+'\n');print('fit',report,flush=True)

def score(split):
    t=pl.read_parquet(FLAT/split/'feeds.parquet')
    off=t['cand_off'].to_numpy();n=t['M'].to_numpy()
    with np.load(CAT/'constants.npz') as f: knots,t0=f['f4_knots'],int(f['t0'])
    with np.load(OUT/'model.npz') as f:model=dict(f)
    time=np.repeat((t['timestamp'].to_numpy()-t0)/86400.,n)
    it,ei,cat,f4=[load(split,'cand_'+k) for k in ('item_id','emb_idx','category_id','f4')]
    reg=np.load(CAT/f'{split}-candidate-regions.npy',mmap_mode='r')
    keyed=np.load(CAT/'item-ids.npy',mmap_mode='r')
    wh=np.searchsorted(keyed,it);seen=(wh<len(keyed))&(keyed[np.minimum(wh,len(keyed)-1)]==it)
    cold=~np.load(OUT/f'{split}-source-history.npy')
    b=bank(split)
    cols=2+8+8+4+4
    x=np.lib.format.open_memmap(OUT/f'{split}.partial.npy',mode='w+',dtype='f4',shape=(len(it),cols))
    x[:]=0
    x[:,0]=cold;x[:,1]=cold&~seen
    sel=np.flatnonzero(cold&(ei>=0))
    for j in range(0,len(sel),BATCH):
        r=sel[j:j+BATCH];a=np.maximum(age(f4[r],knots)-time[r],0).astype('f4')
        emb=b[ei[r]];c=cat[r].astype('i4')
        design_x,_,base=design(emb,c,a,reg[r],model['top'],model['project'])
        m=transform(design_x[:,:base]@model['baseline']);p=transform(design_x@model['weights'])
        nn=neighbors(hash_codes(emb,c,model['planes']),model['tables'])
        x[r,2:]=np.column_stack([m,p-m,nn])
    if not np.isfinite(x).all():raise ValueError('Nonfinite predictions')
    del x
    (OUT/f'{split}.partial.npy').replace(OUT/f'{split}-features.npy')
    desc={'rows':len(it),'cold_no_source_history':int(cold.sum()),'cold_no_impressions_or_history':int((cold&~seen).sum()),
          'cold_with_emb':len(sel),'top_region_coverage_on_cold_with_emb':float(np.isin(reg[sel],model['top']).mean())}
    print(split,desc,flush=True);(OUT/f'{split}.json').write_text(json.dumps(desc,indent=2)+'\n')
if __name__=='__main__':
    if not (OUT/'model.json').exists():learner()
    for s in ('val','test'):
        if not (OUT/f'{s}.json').exists():score(s)
