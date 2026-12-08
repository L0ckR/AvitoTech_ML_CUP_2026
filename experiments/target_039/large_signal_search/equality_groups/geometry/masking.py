"""Jointly hide two whole entities; bound and test action ranking on released f2 boundary values."""
import hashlib,json
import numpy as np
import polars as pl
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from .build import ENTITIES,WORK,HERE,RAW_VAL,LO,HI,dictionary,groups
from .score import kernel
from ...personal_matrix.evaluate import BASE
from ....learner.fit import FIT_END,TUNE_END
from ....position_permutation.refit.evaluate import official_scorer
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg


def pred(query,obs,vals,mu,K):
    if not len(obs):return mu[query]
    A=K[np.ix_(obs,obs)].copy()
    A.flat[::len(obs)+1]+=.5
    return mu[query]+K[np.ix_(query,obs)]@cho_solve(cho_factor(A,check_finite=False),vals-mu[obs],check_finite=False)


def residual(x,b):
    fit=b['fit'];f=b['feed'][fit];z=x[fit].astype('f8');y=b['y'][fit].astype('f8')
    std=z.std(0).clip(.09);z/=std
    offsets=np.r_[0,1+np.flatnonzero(np.diff(f))];n=np.diff(np.r_[offsets,len(f)])
    pos=y/np.repeat(np.add.reduceat(y,offsets),n)
    a=b['anchor'][fit]
    def fun(w):
        s=a+z@w;exp=np.exp(s-np.repeat(np.maximum.reduceat(s,offsets),n));p=exp/np.repeat(np.add.reduceat(exp,offsets),n)
        return -pos@np.log(p.clip(1e-20))/len(n)+.005*(w@w),z.T@(p-pos)/len(n)+.01*w
    sol=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B');assert sol.success
    return (x/std)@sol.x


def mean_rows(records):
    ds={}
    for k,rows in records.items():
        if not rows:ds[k]={'feeds':0};continue
        val=np.stack(rows)
        n=val[:,0];avg=val[:,1:].mean(0)
        ds[k]=dict(feeds=len(n),sampled_pairs=int(n.sum()),
              true_query=float(avg[0]),scrambled_query=float(avg[1]),group_f2_mean=float(avg[2]),popularity=float(avg[3]),
              mae_real=float(avg[4]),mae_shuffled=float(avg[5]),mae_group_f2_mean=float(avg[6]),mean_other_groups=float(avg[7]),within_005_true=float(avg[8]),within_005_shuffled=float(avg[9]),within_005_group_mean=float(avg[10]),within_1e6_true=float(avg[11]))
    return ds


def main():
    path=ENTITIES/'refined.npz';assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((HERE/'production.json').read_text())['hash']
    table=dictionary(path)
    with np.load(WORK/'production.npz') as p:mu=p['mu'];K=kernel(p['corr']);count=p['count']
    with np.load(BASE) as p:b={k:p[k] for k in ('feed','item','raw','ranks','y','held','fit','size','t','anchor')}
    val=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id','timestamp','item_id','category_id','f2']).sort('feed_id')
    records={w:{k:[] for k in ('raw','remove_alias','three_other_groups')} for w in ['early','late']}
    rng=np.random.default_rng(481977);cur=0;covered=[];basef=[];realf=[];shuf=[];gids=[];cate=[];nctx=[]
    for row in val.iter_rows(named=True):
        iid=np.asarray(row['item_id']);o=np.argsort(iid);iid=iid[o]
        f2=np.asarray(row['f2'],np.float32)[o]; gids0=groups(iid,table); cat=np.asarray(row['category_id'])[o]
        n=len(iid);assert np.array_equal(iid,b['item'][cur:cur+n]);ts=row['timestamp']
        # Only groups with unanimous measurements qualify as anchors. The pair test also requires two separate items per target.
        obs=[];values=[];counts=[]
        for g in np.unique(gids0[gids0>0]):
            bucket=f2[gids0==g]
            if np.all(bucket==bucket[0]) and LO<bucket[0]<HI:
                obs.append(g);values.append(bucket[0]);counts.append(len(bucket))
        obs=np.asarray(obs,int);v=np.asarray(values,'f4');cn=np.asarray(counts,int)
        cand=np.flatnonzero(cn>=2)
        if ts>FIT_END and len(cand)>=2 and len(obs)>=3:
            wave='early' if ts<=TUNE_END else 'late'
            a,c=np.triu_indices(len(cand),1);keep=v[cand[a]]!=v[cand[c]]
            a,c=cand[a[keep]],cand[c[keep]]
            samples=rng.permutation(len(a))[:12]
            out={k:[] for k in records[wave]}
            for i in samples:
                j,k=a[i],c[i];q=obs[[j,k]];truth=v[[j,k]];sign=np.sign(truth[0]-truth[1])
                src=np.ones(len(obs),bool);src[[j,k]]=False
                for tag,mask in [('raw',src),('remove_alias',src&~np.isin(v,truth)),
                                 ('three_other_groups',src & (src.sum()>=3))]:
                    if not mask.any():continue
                    valence=v[mask];other=obs[mask]
                    assert not np.isin(q,other).any()
                    true=pred(q,other,valence,mu,K);rand=pred(q,other,rng.permutation(valence),mu,K)
                    opts=[true,rand,mu[q],count[q]]
                    out[tag].append([*[.5+.5*sign*np.sign(z[0]-z[1]) for z in opts],
                                     np.mean(np.abs(true-truth)),np.mean(np.abs(rand-truth)),np.mean(np.abs(mu[q]-truth)),len(other),*[np.mean(np.abs(vv-truth)<=.05) for vv in (true,rand,mu[q])],np.mean(np.abs(true-truth)<=1e-6)])
            for k,l in out.items():
                if l:records[wave][k].append(np.r_[len(l),np.mean(l,axis=0)])
        uq,inv=np.unique(gids0,return_inverse=True)
        p=np.empty(len(uq));null=np.empty(len(uq));number=np.zeros(len(uq),int)
        for i,g in enumerate(uq):
            mask=obs!=g;number[i]=mask.sum()
            p[i]=pred(np.array([g]),obs[mask],v[mask],mu,K)[0]
            null[i]=pred(np.array([g]),obs[mask],rng.permutation(v[mask]),mu,K)[0]
        p=p[inv];null=null[inv];number=number[inv]
        live=(gids0>0)&(number>0)&((f2==0)|(f2==LO)|(f2==HI))
        bas=np.column_stack((np.log1p(count[gids0]),mu[gids0],np.log1p(number)))
        split=np.column_stack((f2==0,f2==LO,f2==HI))
        add=lambda t:np.column_stack((t-mu[gids0],np.abs(t-mu[gids0]),t))[:,None,:]*split[:,:,None]
        basef.append((bas[:,None,:]*split[:,:,None]).reshape(n,-1)*live[:,None])
        realf.append(add(p).reshape(n,-1)*live[:,None]);shuf.append(add(null).reshape(n,-1)*live[:,None])
        covered.append(live);gids.append(gids0);cate.append(cat);nctx.append(number)
        cur+=n
    eligible=np.concatenate(covered); group=np.concatenate(gids);cat=np.concatenate(cate); number=np.concatenate(nctx)
    common=np.vstack(basef);x=np.vstack(realf);sh=np.vstack(shuf)
    delta={'count_only':residual(common[:,[0,3,6]],b),'frequency':residual(common,b),'true_query':residual(np.column_stack((common,x)),b),
           'shuffled':residual(np.column_stack((common,sh)),b)}
    targets=b['y'];rank=b['ranks'];field=b['raw'][:,1];starts=np.r_[0,1+np.flatnonzero(np.diff(b['feed'])),len(rank)]
    predictions={'incumbent':rank}
    predictions.update({k:ordinal(b['feed'],b['item'],b['anchor']+d) for k,d in delta.items()})
    waves={}
    for w,mask in [('early',b['held']&(b['t']<=TUNE_END)),('late',b['held']&(b['t']>TUNE_END))]:
        s={};f=b['feed'][mask];y=targets[mask];comp={}
        for subset,support in [('zero',(field==0)&eligible),('clipped',eligible),('zero_all',field==0),
                               ('clipped_all',(field==0)|(field==LO)|(field==HI))]:
            fixed=rank.copy();moved=rank.copy()
            for lo,hi in zip(starts[:-1],starts[1:]):
                if not mask[lo]:continue
                idx=lo+np.flatnonzero(support[lo:hi])
                if not len(idx):continue
                order=idx[np.lexsort((rank[idx],targets[idx]))];fixed[order]=np.sort(rank[idx])
                # All supported positives first and supported negatives last, with the other items in incumbent order.
                sg=np.sign(targets[idx].astype(float)-.5)*2*len(rank)
                temp=rank[lo:hi].astype(float).copy();temp[idx-lo]+=sg
                moved[lo:hi]=np.argsort(np.argsort(temp,kind='stable'),kind='stable')+1
            checks={}
            for key,prediction in [('fixed_slots',fixed),('free_repositioning',moved)]:
                _,vv=per_feed_ndcg(f,y,prediction[mask]);_,base=per_feed_ndcg(f,y,rank[mask]);checks[key]=float((vv-base).mean())
            hit=support&mask
            s[subset]=dict(rows=int(hit.sum()),positives=int(targets[hit].sum()),feeds=int(len(np.unique(b['feed'][hit]))),oracle_delta=checks)
        frame=pl.DataFrame({'feed_id':f,'target':y})
        for key,prediction in predictions.items():
            _,v=per_feed_ndcg(f,y,prediction[mask]);official=official_scorer()(frame.with_columns(pl.Series('score',prediction[mask])))
            np.testing.assert_allclose(v.mean(),official['ndcg'],atol=1e-12,rtol=0);comp[key]=float(v.mean())
        pool=[]
        for aa,bb in zip(starts[:-1],starts[1:]):
            if not mask[aa]:continue
            for p in aa+np.flatnonzero(eligible[aa:bb]&(targets[aa:bb]==1)):
                neg=aa+np.flatnonzero(eligible[aa:bb]&(targets[aa:bb]==0)&(field[aa:bb]==field[p])&(cat[aa:bb]==cat[p])&(group[aa:bb]!=group[p]))
                if len(neg):
                    k=neg[np.argmin(np.abs(rank[neg]-rank[p]))];pool.append((p,k))
        ag={}
        if pool:
            a,c=np.array(pool).T
            for key in delta:
                d=delta[key][a]-delta[key][c];ag[key]=float(np.mean(.5+.5*np.sign(d)))
        waves[w]={'metrics':comp,'true_minus_incumbent':comp['true_query']-comp['incumbent'],'true_minus_frequency':comp['true_query']-comp['frequency'],'true_minus_count_only':comp['true_query']-comp['count_only'],
              'true_minus_shuffled':comp['true_query']-comp['shuffled'],'bounds':s,'hard_pairs':len(pool),'hard_pair_accuracy_of_added_signal':ag}
    result=dict(query_pair_prediction={w:mean_rows(k) for w,k in records.items()},real_choice=waves)
    (HERE/'double_mask.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)

if __name__=='__main__':main()
