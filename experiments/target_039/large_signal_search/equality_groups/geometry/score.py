"""Transfer measurements and personal actions exclusively between different train-recovered entities."""
import hashlib,json
import numpy as np
import polars as pl
from scipy.linalg import cho_factor,cho_solve
from .build import ENTITIES,WORK,HERE,RAW_VAL,LO,HI,dictionary,groups
from ..rank import enrich_group,logits
from ...personal_matrix.evaluate import BASE
from ....learner.fit import FIT_END,TUNE_END
from ....position_permutation.refit.evaluate import official_scorer
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg


def kernel(corr):
    # Use the positive spectrum so every observed-subset kernel has a valid ridge solve.
    e,v=np.linalg.eigh((corr+corr.T)*.5)
    z=v[:,-32:]*np.sqrt(e[-32:].clip(0))
    z/=np.linalg.norm(z,axis=1,keepdims=True).clip(.3)
    k=z@z.T
    k[0]=0;k[:,0]=0
    return k


def source_history(val,table,res):
    history=[];cats=[];ages=[];waves=[]
    for row in val.iter_rows(named=True):
        ids=np.asarray(row['history__item_id'],int)
        hc=np.asarray(row['history__category_id'],int)
        _,idx=np.unique(ids,return_index=True)
        idx=np.sort(idx[ids[idx]>0])[:128]
        history.append(groups(ids[idx],table));cats.append(hc[idx]);ages.append(np.arange(len(idx)))
        w=int(row['timestamp']>FIT_END)+int(row['timestamp']>TUNE_END)
        waves.append(np.full(len(idx),w))
    heights=[len(h) for h in history]
    h=np.concatenate(history);cat=np.concatenate(cats);age=np.concatenate(ages);wave=np.concatenate(waves)
    band=np.digitize(res['count'][h],[50,150,400,1000,3000,10000,30000,100000])
    strata=((wave*128+cat)*7+np.digitize(age,[2,4,8,16,32,64]))*10+band
    shuffled=h.copy();iu=np.flatnonzero(h>0);perm=iu[np.argsort(strata[iu],kind='stable')]
    rng=np.random.default_rng(1924133)
    for k in np.split(perm,np.flatnonzero(np.diff(strata[perm]))+1):
        if len(k)>1:
            order=rng.permutation(k);shuffled[order]=np.roll(h[order],1)
    return history,np.split(shuffled,np.cumsum(heights)[:-1]),float(np.mean(shuffled[iu]!=h[iu]))


def estimate(q,other,observed,true,kernel_mat,mtx,mu):
    """Predict each requested group without ever looking at its own measured f2."""
    # common anchors for each group: population mean, other-entity mean and coexposure/category transfer.
    out=np.broadcast_to(mu[q,None], (len(q),9)).copy()
    out[:,8]=0
    if not len(other):return out
    query=q[:,None]; context=other[None,:]
    residual=observed-mu[other]
    different=(query!=context)
    for i,field in enumerate((None,'exposure','category','sim','corr')):
        weight=different.astype('f4') if field is None else mtx[field][query,context].clip(0)**2*different
        norm=weight.sum(1)
        out[:,1+i]=mu[q]+(weight@residual)/norm.clip(1e-7)
    w=mtx['sim'][query,context]**2*different
    co=np.clip(mtx['intercept'][query,context]+mtx['beta'][query,context]*observed,0,1)
    out[:,6]=np.where(w.sum(1)>.001,(w*co).sum(1)/w.sum(1).clip(1e-7),mu[q])
    # Compute the exact leave-one-group-out kernel prediction if q is in the observed context.
    block=kernel_mat[np.ix_(other,other)].copy();block.flat[::len(block)+1]+=.5
    chol=cho_factor(block,check_finite=False)
    alpha=cho_solve(chol,residual,check_finite=False)
    out[:,7]=mu[q]+kernel_mat[np.ix_(q,other)]@alpha
    pos=np.searchsorted(other,q).clip(0,len(other)-1);in_source=q==other[pos]
    if in_source.any():
        diag=np.diag(cho_solve(chol,np.eye(len(other),dtype='f4'),check_finite=False))
        out[in_source,7]=observed[pos[in_source]]-alpha[pos[in_source]]/diag[pos[in_source]].clip(.01)
    out[:,8]=np.sum(different,axis=1)
    return out


def hist_scores(q,history,weights,mats):
    if len(history)==0:return np.zeros((len(q),len(mats)*4),np.float32)
    valid=(q[:,None]>0)&(history[None,:]>0)&(q[:,None]!=history[None,:])
    base=np.exp2(-np.arange(len(history),dtype=np.float32)/24)
    vv=valid*base
    attention=vv*weights[None,:]
    out=[]
    for M in mats:
        v=M[q[:,None],history]
        out += [(v*vv).sum(1)/vv.sum(1).clip(.01), np.where(valid,v,0).max(1),
                (v*attention).sum(1)/attention.sum(1).clip(.01),
                (v[:,:12]*vv[:,:12]).sum(1)/vv[:,:12].sum(1).clip(.01)]
    return np.column_stack(out).astype('f4')


def features():
    record=json.loads((HERE/'production.json').read_text())
    refined=ENTITIES/'refined.npz'
    assert record['hash']==hashlib.sha256(refined.read_bytes()).hexdigest()
    table=dictionary(refined)
    with np.load(WORK/'production.npz') as p: mat={k:p[k] for k in p}
    mu=mat['mu'];K=kernel(mat['corr'])
    val=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id','timestamp','user_id','item_id','category_id','f2','history__item_id','history__category_id']).sort('feed_id')
    real,shuffled,changed=source_history(val,table,mat)
    allf={k:[] for k in ('common','real','shuffled','impute','audit','item','feed')}
    rng=np.random.default_rng(38631)
    for i,row in enumerate(val.iter_rows(named=True)):
        ids=np.asarray(row['item_id']);ix=np.argsort(ids);ids=ids[ix]
        f2=np.asarray(row['f2'],np.float32)[ix]
        direct=groups(ids,table)
        # Use exact f2 for production-style enrichment only in ranking, never to evaluate masked f2.
        g,status,mult=enrich_group(f2,direct,np.where(direct>0,1,0))
        known=(direct>0)&(f2>LO)&(f2<HI)
        obs,target=np.unique(direct[known],return_inverse=True)
        obsval=(np.bincount(target,weights=f2[known])/np.bincount(target)).astype('f4') if known.any() else np.zeros(0,'f4')
        h,hsh=real[i],shuffled[i]
        qq,inv=np.unique(np.r_[g,h,hsh,obs],return_inverse=True)
        cp,hh,hs,oo=np.split(inv,np.cumsum([len(g),len(h),len(hsh)]))
        e=estimate(qq,obs,obsval,True,K,mat,mu)
        # For the sham, remove the test group first, then permute only the other-group measurements.
        if len(obs)>=2:
            evalmat=e[oo].copy(); sh=[]; stricter=[]; strict_truth=[]
            for j,grp in enumerate(obs):
                leave=np.arange(len(obs))!=j
                v=obsval[leave];o=obs[leave]
                sh.append(estimate(np.array([grp]),o,rng.permutation(v),False,K,mat,mu)[0])
                # Diagnostic against accidental exact duplication of the measurement across entity IDs.
                distinct=np.abs(v-obsval[j])>1e-6
                if distinct.any():
                    stricter.append(estimate(np.array([grp]),o[distinct],v[distinct],False,K,mat,mu)[0])
                    strict_truth.append(obsval[j])
            arr=np.asarray(sh)
            for typ,data,y in [(0,evalmat,obsval),(1,arr,obsval),(2,np.array(stricter),np.array(strict_truth))]:
                if len(y):
                    allf['audit'].append(np.column_stack((np.full(len(y),row['feed_id']),np.full(len(y),typ),np.full(len(y),row['timestamp']),y,data)).astype('f8'))
        # Recency-weighted affinities of groups that are different from this candidate's current group.
        t=(e[:,7]+e[:,4])*.5
        att=np.exp(np.clip(3*t,-3,3))
        baseline=hist_scores(qq,h,att[hh],(mat['exposure'],mat['category']))
        own=hist_scores(qq,h,att[hh],(mat['sim'],K))
        fake=hist_scores(qq,hsh,att[hs],(mat['sim'],K))
        cstat=np.column_stack((f2,status==1,status==2,np.log1p(mult),np.log1p(mat['count'][g]),mu[g],
                     e[cp,1:4],baseline[cp])).astype('f4')
        z=np.column_stack((e[cp,4:8],e[cp,4:8]-f2[:,None],np.log1p(e[cp,8]),(e[cp,4:8]-mu[g,None])*(f2==0)[:,None]))
        allf['common'].append(cstat);allf['real'].append(own[cp]);allf['shuffled'].append(fake[cp]);allf['impute'].append(z.astype('f4'))
        allf['item'].append(ids); allf['feed'].append(np.full(len(g),row['feed_id'],dtype=np.int32))
    np.savez(WORK/'validation.npz',**{k:np.concatenate(a) for k,a in allf.items()})
    return record,changed


def reconstruction(z):
    out={}
    keys=('group_prior','buyer_mean','exposure','category','pair_distance','pair_correlation','pair_affine','kernel')
    for name,tm in [('early',(z[:,2]>FIT_END)&(z[:,2]<=TUNE_END)),('late',z[:,2]>TUNE_END)]:
        by={}
        for t in range(3):
            zz=z[tm&(z[:,1]==t)]
            fid,inv,c=np.unique(zz[:,0],return_inverse=True,return_counts=True);w=1/c[inv]
            y=zz[:,3];p=zz[:,4:12].clip(0,1)
            mse=np.average((p-y[:,None])**2,axis=0,weights=w)
            by[['different_groups','other_f2_shuffled','exclude_identical_values'][t]]=dict(feeds=len(fid),group_cells=len(y),rmse={k:float(v) for k,v in zip(keys,np.sqrt(mse))})
        out[name]=by
    return out


def main():
    record,changed=features()
    with np.load(WORK/'validation.npz') as p: v=dict(p)
    with np.load(BASE) as p:b={k:p[k] for k in ('feed','item','ranks','y','held','fit','size','t','anchor')}
    np.testing.assert_array_equal(v['item'],b['item']);np.testing.assert_array_equal(v['feed'],b['feed'])
    common=v['common']; imp=v['impute'];own=v['real'];sham=v['shuffled']
    scores={'incumbent':b['ranks']}
    for k,x in [('common',common),('imputed',np.column_stack((common,imp))),
        ('own',np.column_stack((common,imp,own))),('shuffled',np.column_stack((common,imp,sham)))]:
        score=logits(b,x,True)
        if isinstance(score,tuple):score=score[0]
        scores[k]=ordinal(b['feed'],b['item'],score)
    nd={}
    for label,used in [('early',b['held']&(b['t']<=TUNE_END)),('late',b['held']&(b['t']>TUNE_END))]:
        ys=b['y'][used];f=b['feed'][used];frame=pl.DataFrame({'feed_id':f,'target':ys});m={}
        for k,vv in scores.items():
            _,nodes=per_feed_ndcg(f,ys,vv[used])
            off=official_scorer()(frame.with_columns(pl.Series('score',vv[used])))
            np.testing.assert_allclose(off['ndcg'],nodes.mean(),rtol=0,atol=1e-12);m[k]=float(nodes.mean())
        zero=(common[used,0]==0)&(common[used,1]>0)&(imp[used,8]>0)
        nd[label]=dict(ndcg=m,own_minus_incumbent=m['own']-m['incumbent'],own_minus_shuffled=m['own']-m['shuffled'],
           own_minus_imputed=m['own']-m['imputed'],zero_f2_supported=int(zero.sum()),zero_candidates=int((common[used,0]==0).sum()),
           zero_positive_supported=int(ys[zero].sum()))
    result=dict(source=record,history_permutation_changed=changed,reconstruction=reconstruction(v['audit']),ranking=nd)
    (HERE/'scores.json').write_text(json.dumps(result,indent=2)+'\n');print(nd,flush=True)

if __name__=='__main__':main()
