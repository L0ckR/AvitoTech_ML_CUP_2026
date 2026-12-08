"""Within-type standardized listing coordinates and cross-category revealed preferences."""
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from ..choice_expert.data import WORK as CHOICE
from ..equality_groups.substitutes.sample import WORK as PAIRS
from ..market.graph import RAW_TRAIN, RAW_VAL, embeddings

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-facet-choices')
CUT=1789689600
WIDTH=16
TOPICS=192
D=128
TYPES=64
SEED=817562


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-7)


def assign(x,model):
    short=x[:,:24]
    return (short@model['centers'].T-.5*np.sum(model['centers']**2,axis=1)).argmax(axis=1)


def dictionary(tab,ix,cat,fit,rng):
    rr=rng.choice(fit,min(145000,len(fit)),replace=False)
    ids=ix[rr,:2].flatten(); cats=cat[rr,:2].flatten(); keep=ids>=0
    X=unit(tab[ids[keep]].astype('f4')); cats=cats[keep]
    mean=X.mean(0,dtype='f8').astype('f4')
    H=X-mean; eig,V=np.linalg.eigh(H.T@H); basis=V[:,::-1].copy(); x=H@basis
    sub=x[rng.choice(len(x),65000,replace=False),:24];centers=sub[rng.choice(len(sub),TOPICS,replace=False)].copy()
    for epoch in range(7):
        q=assign(sub,dict(centers=centers))
        counts=np.bincount(q,minlength=TOPICS); sums=np.zeros_like(centers);np.add.at(sums,q,sub); mask=counts>0
        centers[mask]=sums[mask]/counts[mask,None]
    model=dict(mean=mean,basis=basis,centers=centers)
    topics=np.concatenate([assign(x[j:j+4096],model) for j in range(0,len(x),4096)])
    key=cats.astype(int)*TOPICS+topics
    def stats(labels,shape):
        count=np.bincount(labels,minlength=shape).astype('f4')
        sums=np.zeros((shape,D),'f4');squares=sums.copy()
        np.add.at(sums,labels,x);np.add.at(squares,labels,x*x)
        return count,sums,squares
    nc,sc,vc=stats(topics,TOPICS); ng,sg,vg=stats(key,TYPES*TOPICS)
    ac=sc/nc[:,None].clip(1); ac2=vc/nc[:,None].clip(1)
    prior=48.; mu=(sg+prior*np.tile(ac,(TYPES,1)))/(ng[:,None]+prior)
    m2=(vg+prior*np.tile(ac2,(TYPES,1)))/(ng[:,None]+prior)
    model.update(mu=mu,invstd=1/np.sqrt((m2-mu**2).clip(.000015)))
    return model


def encode(indices,cat,table,model):
    shape=indices.shape; ids=indices.ravel(); cats=cat.ravel().astype(int).clip(0,TYPES-1)
    geom=unit(table[ids.clip(0)].astype('f4')); geom[ids<0]=0
    x=(geom-model['mean'])@model['basis']
    t=assign(x,model)
    f=((x-model['mu'][cats*TOPICS+t])*model['invstd'][cats*TOPICS+t]).clip(-4,4)
    f[ids<0]=0
    return geom.reshape(*shape,D),f.reshape(*shape,D)


def get_history(h,cat,table,model):
    return encode(h,cat,table,model)


def profile(f,hcat,valid,cat):
    same=(hcat==cat[:,None])&valid; other=(hcat!=cat[:,None])&valid
    wt=np.exp(-np.arange(hcat.shape[1],dtype='f4')/14)
    def summ(g):
        w=g*wt
        return (f*w[:,:,None]).sum(1)/w.sum(1)[:,None].clip(.01)
    return summ(other),summ(same),same.sum(1),other.sum(1)


def read_train():
    p=dict(np.load(PAIRS/'pairs.npz'))
    with np.load(CHOICE/'train.npz') as src:
        a={k:src[k][p['row']] for k in ['uid','user','timestamp','hist_idx','hcat']}
    a.update(ix=p['ix'][:,:2],category=p['cat'][:,0],slot=p['slot'][:,:2],raw=p['raw'][:,:2],sim=p['diagnostic'][:,0])
    return a


def donor_ids(groups,fit,rng,uid):
    groups=np.asarray(groups,int)
    dest=np.full(len(groups),-1,int)
    for key in np.unique(groups):
        pool=fit[groups[fit]==key]
        if not len(pool):continue
        at=np.flatnonzero(groups==key); sel=rng.choice(pool,len(at))
        for _ in range(5):
            bad=(uid[sel]==uid[at])
            if not bad.any():break
            sel[bad]=rng.choice(pool,bad.sum())
        dest[at]=np.where(uid[sel]!=uid[at],sel,-1)
    return dest


def feat(d,table,model):
    n=len(d['uid']); fields={k:np.zeros((n,D),'f4') for k in ['other','same','delta']};metrics=[];ncounts=[]
    for j in range(0,n,256):
        sl=slice(j,j+256);cat=d['category'][sl];h=d['hist_idx'][sl,:WIDTH]; hc=d['hcat'][sl,:WIDTH]
        hg,hf=get_history(h,hc,table,model);g,ff=encode(d['ix'][sl],np.broadcast_to(cat[:,None],d['ix'][sl].shape),table,model)
        cross,within,s,o=profile(hf,hc,h>=0,cat)
        fields['other'][sl]=cross; fields['same'][sl]=within;fields['delta'][sl]=ff[:,0]-ff[:,1]; ncounts.append(np.c_[s,o])
        u=unit(d['user'][sl].astype('f4'));cs=g@hg.transpose(0,2,1); good=h>=0;valid=good.any(1);m=np.where(good[:,None,:],cs,-1).max(2);m[~valid]=0
        var=[(g*u[:,None]).sum(-1),m,((cs*good[:,None,:]).sum(2)/good.sum(1).clip(1)[:,None])]
        for same in [False,True]:
            z=((hc==cat[:,None])==same)&good;m=np.where(z[:,None,:],cs,-1).max(2);m[~z.any(1)]=0;var.append(m)
        for raw in range(5):var.append(d['raw'][sl,:,raw].astype('f4'))
        metrics.append(np.stack([z[:,0]-z[:,1] for z in var],axis=1))
    return fields,np.vstack(metrics),np.vstack(ncounts)


def whiten(x,ridge):
    gram=x.T@x/len(x)
    eig,V=np.linalg.eigh(gram)
    return (V*(1/np.sqrt(eig.clip(0)+ridge))[None,:])@V.T


def direction(g,d,rows):
    x=g[rows];y=d[rows];X=x-x.mean(0);Y=y-y.mean(0)
    a=whiten(X,.20);b=whiten(Y,.20)
    c=(X@a).T@(Y@b)/len(X);U,s,V=np.linalg.svd(c,full_matrices=False)
    return (a@((U[:,:24]*s[:24])@V[:24])@b).astype('f4')


def fit_logit(x,ii):
    scale=x[ii].std(0).clip(.02);z=(x[ii]/scale).astype('f8')
    def loss(w): 
        v=z@w
        return np.logaddexp(0,-v).mean()+.002*(w@w),-z.T@expit(-v)/len(v)+.004*w
    sol=minimize(loss,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True);return sol.x/scale


def summaries(x):
    return {'correct':float(np.mean((x>0)+.5*(x==0))),'n':len(x),'mean':float(x.mean())}


def main():
    rng=np.random.default_rng(SEED);tbl=embeddings(RAW_TRAIN);d=read_train();n=len(d['uid']); early=(d['timestamp']<CUT)&(d['uid']>0)
    # Separate witness and calibration users from embedding-learning buyers.
    hashes=d['uid'].astype(np.uint64)*np.uint64(2654435761)%np.uint64(4294967296); bucket=hashes%101
    train=np.flatnonzero(early&(bucket<74));cal=np.flatnonzero(early&(bucket>=74)&(bucket<88))
    held=np.flatnonzero((d['timestamp']>=CUT)&(d['uid']>0)&(bucket>=88))
    held=rng.permutation(held);_,unique=np.unique(d['uid'][held],return_index=True);held=held[unique]
    assert not np.intersect1d(d['uid'][train],d['uid'][held]).size
    model=dictionary(tbl,d['ix'],np.broadcast_to(d['category'][:,None],d['ix'].shape),train,rng)
    np.savez(WORK/'dict.npz',**model)
    field,base,counts=feat(d,tbl,model)
    groups=d['category'].astype(int)*16+np.minimum(counts[:,0],3)*4+np.minimum(counts[:,1],3)
    donor=donor_ids(groups,train,rng,d['uid']); donor_table={}
    slopes={};sigs={}
    blocks={}
    for name in ['other','same']:
        history=field[name]; control=history[donor.clip(0)].copy();control[donor<0]=0
        donor_table[name]=history[train].astype('f2')
        for tag,x in [('real',history),('donor',control)]:
            w=direction(x,field['delta'],train);slopes[name+'_'+tag]=w
            blocks[name+'_'+tag]=np.einsum('ij,ij->i',x@w,field['delta'])
    np.savez(WORK/'model.npz',**slopes)
    np.savez(WORK/'donor.npz',groups=groups[train],**donor_table)
    earlier=np.unique(d['ix'][train].ravel());cold=~np.isin(d['ix'][held],earlier).any(1)
    close=d['sim'][held]>=.90
    from research.semantic_ids_20261118.quantize import encode as sid_encode
    with np.load(Path('research/semantic_ids_20261118/codebooks.npz')) as book:
        sid=sid_encode(tbl[d['ix'][held].ravel()],(book['first'],book['second'])).reshape(len(held),2,2)
    same_sid=(sid[:,0]==sid[:,1]);strict=(same_sid.all(1))&cold
    # Position-only nuisance terms are restricted to the nonrandomized production witness.
    pos=d['slot'].astype(float)
    signed=np.stack([np.log1p(pos[:,0])-np.log1p(pos[:,1]),(pos[:,0]==1).astype(float)-(pos[:,1]==1)],axis=1)
    withslot=np.c_[base,signed]
    baselog=base@fit_logit(base,cal)
    for name,z in blocks.items():
        mat=np.c_[base,z];sigs['base_plus_'+name]=mat@fit_logit(mat,cal);sigs[name]=z
    sigs['base']=baselog
    for k,z in blocks.items():
        zin=np.c_[withslot,z];sigs['with_slot_plus_'+k]=zin@fit_logit(zin,cal)
    sigs['with_slot']=withslot@fit_logit(withslot,cal)
    result={'train':len(train),'calibrate':len(cal),'held':len(held),'pairs_total':n,'mean_cosine':float(d['sim'][held].mean()),'cov_other_held':float((counts[held,1]>0).mean()),'cov_same_held':float((counts[held,0]>0).mean()),'diagnostics':{}}
    for scope,m in [('all',np.ones(len(held),bool)),('unseen_vector_rows',cold),('tight_and_unseen',close&cold),('same_sid_1_and_unseen',same_sid[:,0]&cold),('same_sid_2_and_unseen',strict),('different_category_history_available',counts[held,1]>0),('same_category_history_available',counts[held,0]>0)]:
        result['diagnostics'][scope]={k:summaries(z[held[m]]) for k,z in sigs.items()}
    def fixed_lost(a,b,mask):
        A=sigs[a][held[mask]];B=sigs[b][held[mask]]
        return {'fixed':int(((A>0)&(B<=0)).sum()),'lost':int(((A<=0)&(B>0)).sum())}
    result['same_sid2_unseen_pairs']=int(strict.sum())
    result['fixed_lost']={scope:{n:fixed_lost('base_plus_'+n+'_real','base',sel) for n in ('other','same')} for scope,sel in [('all',np.ones(len(held),bool)),('same_sid2_unseen',strict),('same_sid1_unseen',same_sid[:,0]&cold)]}
    (HERE/'matched.json').write_text(json.dumps(result,indent=2)+'\n');print(result['diagnostics']['all'],flush=True)

if __name__=='__main__':main()
