"""Cross-fit the expected transfer of a source listwise gradient to chronological target buyers."""
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import rankdata, spearmanr

from ..dec04_exposure import fit
from ..dec04_shift import sample
from ..fdx_pilot.adapt import temporal_split

OUT = fit.OUT.parent / "dec05_gradient"
SEED = 512053
ARM_SIZE = 24576
PILOT = 8192
PHI = [
    "f1_z", "f2_z", "f3_z", "f4_z", "f5_z", "cos_user", "max_history", "centrality",
    "ctx_nd_knn_h_dev", "ctx_nd_knn_u_dev", "ctx_hn_soft05", "ctx_hs_mutual",
    "history_category_8", "history_category_256", "item_norm", "user_dot_raw",
    "closest_age", "best_minus_second", "newest_cos", "closest_in_category",
    "recent4_logmeanexp", "recent64_logmeanexp", "type2_peak", "type5plus_peak",
]


def buyer_fold(users, feeds, k):
    key=np.where(users>0,users,-1-feeds.astype('i8'))
    return pl.Series(key).hash(seed=SEED).to_numpy()%k


def sha(a):
    return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()


def take_rows(starts,sizes):
    return np.arange(sizes.sum())+np.repeat(starts-sizes.cumsum()+sizes,sizes)


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    table=pl.read_parquet(fit.FLAT/'train/feeds.parquet')
    users=table['user_id'].to_numpy()
    donors=np.load(sample.OUT/'density.npz')
    small=np.load(sample.OUT/'arms.npz')
    folders=(sample.OUT/'train',fit.OUT/'train')
    stores=[]
    for f in folders:
        with np.load(f/'roster.npz') as r:stores.append(dict(r))
    pool=np.union1d(small['uniform'],stores[1]['ids'][stores[1]['uniform']])
    if len(pool)!=56035:raise ValueError('Uniform common subpanel changed.')
    rest=np.setdiff1d(stores[0]['ids'],pool)
    rest=rest[~np.isin(users[rest],users[pool][users[pool]>0])]
    pilot=np.sort(np.random.default_rng(SEED+1).choice(rest,PILOT,replace=False))
    ids=np.union1d(pool,pilot)
    if np.isin(ids,donors['ids']).sum()!=len(ids):raise ValueError('Non-eligible training buyer')
    vu,tu=[pl.read_parquet(fit.FLAT/s/'feeds.parquet',columns=['user_id'])['user_id'].to_numpy() for s in ('val','test')]
    forbidden=np.union1d(vu[vu>0],tu[tu>0])
    if np.isin(users[ids],forbidden).any():raise ValueError('Validation or test buyer leaked into source pool')
    n=table['M'].to_numpy()[ids].astype('i8')
    starts=n.cumsum()-n
    info=json.loads((folders[0]/'info.json').read_text())
    x=np.lib.format.open_memmap(OUT/'features.tmp.npy',mode='w+',dtype='f4',shape=(int(n.sum()),len(info['features'])))
    y=np.zeros(n.sum(),'f4');pos=np.zeros(n.sum(),'i2')
    used=np.zeros(len(ids),bool)
    for folder,st in zip(folders,stores):
        if info['features']!=json.loads((folder/'info.json').read_text())['features']:
            raise ValueError('Source feature set changed')
        xx=np.load(folder/'x.npy',mmap_mode='r')
        take=np.flatnonzero(~used & np.isin(ids,st['ids']))
        loc=np.searchsorted(st['ids'],ids[take])
        for i in range(0,len(take),512):
            t=take[i:i+512];l=loc[i:i+512];m=n[t]
            if not np.array_equal(m,st['starts'][l+1]-st['starts'][l]):raise ValueError('Source slate length mismatch')
            a=take_rows(st['starts'][l],m);b=take_rows(starts[t],m)
            x[b]=fit.prepare_x(xx[a],info);y[b]=st['labels'][a];pos[b]=st['positions'][a]
        used[take]=True
    if not used.all():raise ValueError('Source features missing')
    del x
    (OUT/'features.tmp.npy').replace(OUT/'features.npy')
    loc=np.searchsorted(donors['ids'],ids)
    cf=sample.summarize(table,ids,'train')
    np.save(OUT/'context.npy',cf)
    np.savez(OUT/'source.npz',ids=ids,n=n,y=y,pos=pos,users=users[ids],feed=table['feed_id'].to_numpy()[ids],
             prob=donors['prandom'][loc],ratio=donors['ratio'][loc],pilot=np.isin(ids,pilot),pool=np.isin(ids,pool))
    (OUT/'source-info.json').write_text(json.dumps(info,indent=2))
    print('source cached',len(pool),len(pilot),len(y),flush=True)


def design(x, names, n):
    selected=[names.index(k) for k in PHI]
    feat=x[:,selected].astype('f4',copy=False)
    start=n.cumsum()-n;groups=np.repeat(np.arange(len(n)),n)
    feat-=((np.add.reduceat(feat,start,axis=0,dtype='f8')/n[:,None]).astype('f4'))[groups]
    scale=np.sqrt(np.add.reduceat(feat*feat,start,axis=0,dtype='f8')/n[:,None]).astype('f4').clip(.0001)
    feat/=scale[groups]
    np.clip(feat,-4,4,out=feat)
    return np.ascontiguousarray(np.column_stack([feat,np.maximum(feat-0.7,0),feat[:,0]*feat[:,5],feat[:,3]*feat[:,6],feat[:,4]*feat[:,7],feat[:,5]*feat[:,6]]))


def cell(n,pos):
    return np.repeat(np.digitize(n,fit.SIZE_BINS),n)*(len(fit.POS_BINS)+1)+np.digitize(pos,fit.POS_BINS)


def probabilities(phi,n,off,beta):
    starts=n.cumsum()-n
    g=np.repeat(np.arange(len(n)),n)
    eta=phi@beta+off
    mx=np.maximum.reduceat(eta,starts)
    v=np.exp(eta-mx[g]);norm=np.add.reduceat(v,starts)
    return v/norm[g],np.log(norm)+mx


def listwise(phi,n,y,off,beta):
    starts=n.cumsum()-n;g=np.repeat(np.arange(len(n)),n)
    p,logz=probabilities(phi,n,off,beta)
    k=np.add.reduceat(y,starts)
    gain=np.r_[0,np.cumsum(1/np.log2(2+np.arange(int(k.max()))))]
    wt=np.divide(k,gain[k.astype('i4')],out=np.zeros(len(k)),where=k>0)
    target=y/np.maximum(k,1)[g]
    resid=(p-target)*wt[g]
    loss=(wt*logz).sum()-target@(wt[g]*(phi@beta+off))
    return loss, resid, p, wt


def fit_linear(phi,n,y,off):
    penalty=.08
    def objective(beta64):
        beta=beta64.astype('f4')
        loss,resid,p,w=listwise(phi,n,y,off,beta)
        value=float(loss/len(n)+penalty*.5*(beta@beta))
        grad=(phi.T@resid.astype('f4'))/len(n)+penalty*beta
        return value,grad.astype('f8')
    opt=minimize(objective,np.zeros(phi.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':65,'ftol':3e-9})
    beta=opt.x.astype('f4')
    _,_,p,w=listwise(phi,n,y,off,beta)
    starts=n.cumsum()-n
    wm=w/len(n)
    v=phi*(np.sqrt(p*np.repeat(wm,n)).astype('f4')[:,None])
    expectation=np.add.reduceat(phi*p.astype('f4')[:,None],starts,axis=0)
    h=v.T@v-(expectation*wm.astype('f4')[:,None]).T@expectation
    h+=np.eye(h.shape[0])*(penalty+.05)
    return beta,h,dict(iterations=opt.nit,converged=bool(opt.success),loss=opt.fun)


def donor_gradients(data,x,columns):
    n=data['n'];start=n.cumsum()-n;pil=np.flatnonzero(data['pilot'])
    ix=take_rows(start[pil],n[pil]);py=data['y'][ix]
    z=cell(n[pil],data['pos'][ix]);used=np.repeat(data['prob'][pil]>=.8,n[pil])
    shape=(len(fit.SIZE_BINS)+1,len(fit.POS_BINS)+1)
    imp=np.bincount(z[used],minlength=np.prod(shape)).reshape(shape)
    clicks=np.bincount(z[used],weights=py[used],minlength=np.prod(shape)).reshape(shape)
    prior=(clicks.sum(axis=0)+3)/(imp.sum(axis=0)+100)
    table=logit(np.clip((clicks+100*prior)/(imp+100),.0001,.9999)).ravel().astype('f4')
    phi=design(x[ix],columns,n[pil])
    beta,h,report=fit_linear(phi,n[pil],py,table[z])
    del phi
    pool=np.flatnonzero(data['pool']);result=[]
    for j in range(0,len(pool),512):
        ii=pool[j:j+512];m=n[ii];r=take_rows(start[ii],m)
        phi=design(x[r],columns,m)
        _,g,_,_=listwise(phi,m,data['y'][r],table[cell(m,data['pos'][r])],beta)
        result.append(np.add.reduceat(phi*g.astype('f4')[:,None],m.cumsum()-m,axis=0))
    return np.vstack(result),beta,h,report


def target_gradients(columns,beta):
    table,fitids,waves=temporal_split()
    x,info,r=fit.matrix('val')
    if columns!=info['features']:raise ValueError('Validation features differ')
    n=np.diff(r['starts']);result=[]
    for i in range(0,len(fitids),512):
        sel=fitids[i:i+512];m=n[sel];ix=take_rows(r['starts'][sel],m)
        phi=design(fit.prepare_x(x[ix],info),columns,m)
        _,g,_,_=listwise(phi,m,r['labels'][ix],0.,beta)
        result.append(np.add.reduceat(phi*g.astype('f4')[:,None],m.cumsum()-m,axis=0))
    return np.vstack(result),table,fitids


def select():
    with np.load(OUT/'source.npz') as f:data=dict(f)
    x=np.load(OUT/'features.npy',mmap_mode='r')
    columns=json.loads((OUT/'source-info.json').read_text())['features']
    gs,beta,h,report=donor_gradients(data,x,columns)
    gt,val,eligible=target_gradients(columns,beta)
    vfold=buyer_fold(val['user_id'].to_numpy(),val['feed_id'].to_numpy(),2)
    pool=np.flatnonzero(data['pool'])
    ids=data['ids'][pool];u=data['users'][pool]
    donors=buyer_fold(u,data['feed'][pool],3)
    ctx=np.load(OUT/'context.npy')[pool]
    ratio=np.clip(data['ratio'][pool],.05,20)
    shared=np.random.default_rng(SEED+2).exponential(size=len(ids))
    def cohort(odds):
        sel=np.sort(np.argpartition(shared/odds,ARM_SIZE-1)[:ARM_SIZE])
        return ids[sel]
    arms={'uniform':cohort(1.),'density':cohort(ratio)}
    receipt=dict(source_pool=len(pool),source_pool_sha=sha(ids),pilot_sha=sha(data['ids'][data['pilot']]),source_pilot=PILOT,
                 target_fit=len(eligible),target_fit_sha=sha(eligible),pilot=report,regressions={},arms={})
    for arm,wanted in [('full',np.ones(len(eligible),bool)),('fold0',vfold[eligible]!=0),('fold1',vfold[eligible]!=1)]:
        direction=np.linalg.solve(h,gt[wanted].mean(axis=0))
        benefit=gs@direction
        lower,upper=np.quantile(benefit,[.01,.99])
        y=benefit.clip(lower,upper)
        pred=np.zeros(len(y),'f4')
        for k in range(3):
            use=donors!=k
            checked=u[~use]
            if np.isin(u[use],checked[checked>0]).any():raise ValueError('Source selector regressor buyer leakage')
            ds=lgb.Dataset(ctx[use],label=y[use],feature_name=sample.FEATURES)
            booster=lgb.train(dict(objective='regression',num_leaves=15,min_data_in_leaf=200,learning_rate=.04,verbosity=-1,
                                   num_threads=3,force_col_wise=True,feature_fraction=1.,lambda_l2=12,deterministic=True,seed=SEED),ds,num_boost_round=100)
            pred[~use]=booster.predict(ctx[~use],num_threads=3)
            booster.save_model(str(OUT/f'select-{arm}-{k}.lgb'))
        u_pct=(rankdata(pred)-.5)/len(pred)
        speed=np.exp(3*(u_pct-.5))
        arms['align-'+arm]=cohort(speed)
        arms['joint-'+arm]=cohort(ratio*np.sqrt(speed))
        receipt['regressions'][arm]=dict(target_fit=int(wanted.sum()),target_fit_sha=sha(eligible[wanted]),oof_spearman=float(spearmanr(pred,benefit).statistic),
                                         oof_rmse=float(np.sqrt(np.mean((pred-y)**2))),base_rmse=float(y.std()),source_buyer_folds=3)
        print('regression',arm,receipt['regressions'][arm],flush=True)
    for k,selected in arms.items():
        loc=np.searchsorted(ids,selected)
        receipt['arms'][k]={'count':len(selected),'fidx_sha':sha(selected),'mean_density':float(ratio[loc].mean()),'size':float(data['n'][pool][loc].mean()),
                           'shared_with_uniform':int(np.isin(selected,arms['uniform']).sum())}
    np.savez(OUT/'arms.npz',**arms)
    (OUT/'selection.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':
    if not (OUT/'source-info.json').exists():prepare()
    select()
