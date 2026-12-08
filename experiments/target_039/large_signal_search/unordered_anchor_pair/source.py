"""Learn the pre-display contrast between two positive rows, with a matched ordinary-order control."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from ..conditional_audience.data import CUT,WORK as CENSUS
from ..sequential_transducer.data import Shard,parts,vectors

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-unordered-anchor-pair')
SEED=2450781


def raw_features(x,rank,uc,cos,match,category):
    x=np.asarray(x,'f4');rank=np.asarray(rank,'f4')
    cos=cos.astype('f4')
    valid=cos!=-128
    c=cos/127
    h=len(cos)
    score=np.column_stack((uc,np.where(valid[:,0],c[:,0],0),
                           np.where(valid.any(1),np.where(valid,c,-2).max(1),0),
                           np.divide((c*valid).sum(1),valid.sum(1),out=np.zeros(h),where=valid.any(1)),
                           valid[:,0],valid.any(1),match[:,0],match.mean(1)))
    cats=(category[:,None]==np.arange(64)[None,:]).astype('f4')
    return np.column_stack((x,rank,np.maximum(rank-.25,0),np.maximum(rank-.75,0),
                            x==0,x==1,score,score[:,0]*score[:,2],score[:,1]*score[:,6],cats)).astype('f4')


def cosine(a,b,valid):
    a=a.astype('f4');b=b.astype('f4')
    norm=np.sqrt(np.einsum('...j,...j->...',a,a)*np.einsum('...j,...j->...',b,b))
    good=valid & (norm>0)
    return np.divide(np.einsum('...j,...j->...',a,b),norm,out=np.zeros_like(norm),where=good),good


def source_features(sh,rr,menu,bank):
    row=rr.flatten()
    g=np.repeat(menu,rr.shape[1]); cv=sh.idx[row]>=0
    v=bank[sh.idx[row].clip(min=0)]
    uc,_=cosine(v,sh.user[g],cv)
    cat=sh.cat[row]
    sums=[];matches=[]
    for k in range(8):
        hi=sh.hidx[g,k]
        val,good=cosine(v,bank[hi.clip(min=0)],cv&(hi>=0)&(k<sh.hlen[g]))
        sums.append(np.where(good,np.rint(127*val),-128).astype('i1'))
        matches.append((k<sh.hlen[g])&(sh.hcat[g,k]==cat))
    design=raw_features(sh.x[row],sh.rank2[row].astype('f4')/(2*sh.size[g,None]),
                        uc,np.column_stack(sums),np.column_stack(matches),cat)
    return design.reshape((len(menu),rr.shape[1],-1))


def fit(x,y):
    sd=np.sqrt(np.mean(x.astype('f8')**2,axis=0)).clip(.05)
    a=x/sd
    def loss(beta):
        z=(a@beta)*y
        return np.logaddexp(0,-z).mean()+.02*(beta@beta)/2, -(a.T@(y*expit(-z)))/len(y)+.02*beta
    result=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':80,'ftol':1e-11})
    assert result.success, result.message
    return result.x/sd


def main():
    WORK.mkdir(exist_ok=True)
    ro=pl.read_parquet(CENSUS/'roster.parquet').sort('feed_id')
    rng=np.random.default_rng(SEED)
    pick=ro.filter(pl.Series(rng.integers(0,3,size=len(ro))==0))
    keyset=set(pick['feed_id'].to_list())
    bank=vectors('train')
    chunks=[];pairs=[];dates=[];ids=[];geometry=[]
    total=0
    for part in parts('train'):
        sh=Shard('train',part)
        pos=np.asarray(sh.pos); y=np.asarray(sh.target)
        K=np.add.reduceat(y,sh.offset[:-1])
        keep=np.array([int(f) in keyset for f in sh.feed])&(K==2)
        total+=int(keep.sum())
        menus=[];chosen=[]
        for g in np.flatnonzero(keep):
            begin,end=sh.offset[g:g+2]
            yp=np.flatnonzero(y[begin:end])+begin
            a,b=yp[np.argsort(pos[yp])]
            if pos[a]==pos[b]:continue
            block=np.arange(begin,end)[y[begin:end]==0]
            aa=block[(sh.cat[block]==sh.cat[a])&(abs(pos[block]-pos[a])<=5)]
            bb=block[(sh.cat[block]==sh.cat[b])&(abs(pos[block]-pos[b])<=5)]
            if not len(aa) or not len(bb):continue
            dist=abs(pos[aa,None]-pos[a])+abs(pos[bb]-pos[b])[None,:]
            dist=np.where(pos[aa,None]<pos[bb][None,:],dist,100)
            if dist.min()>=100:continue
            ia,ib=np.unravel_index(dist.argmin(),dist.shape)
            menus.append(g);chosen.append([a,b,aa[ia],bb[ib]])
        if not menus:continue
        menus=np.asarray(menus);chosen=np.asarray(chosen)
        design=source_features(sh,chosen,menus,bank)
        chunks.append(design[:,1]-design[:,0]);pairs.append(design[:,3]-design[:,2])
        dates.append(np.asarray(sh.timestamp[menus]));ids.append(np.asarray(sh.uid[menus]))
        geometry.append(pos[chosen].astype('i4'))
    x=np.concatenate(chunks);zero=np.concatenate(pairs)
    times=np.concatenate(dates);uid=np.concatenate(ids)
    assert len(x)==len(np.unique(uid))
    train=times<CUT;held=~train
    signs=rng.choice([-1.,1.],size=len(x))
    models=[]
    ys=np.ones(len(x))
    for features,y_train in ((x,ys),(x,signs),(zero,ys)):
        models.append(fit(features[train],y_train[train]))
    coef=np.stack(models)
    np.save(WORK/'coef.npy',coef)
    geo=np.concatenate(geometry)
    def acc(v):
        return ((v>0)+.5*(abs(v)<=1e-12)).mean(0).tolist()
    report=dict(two_positive_menus=total,retained=len(x),train=int(train.sum()),held=int(held.sum()),features=x.shape[1],
                held_positive_order=acc(x[held]@coef.T),held_matched_zero_order=acc(zero[held]@coef.T),
                mean_abs_position_difference=abs(geo[:,:2]-geo[:,2:]).mean(0).tolist(),
                last_source=int(times.max()),source_pairs_updated=int(len(x)))
    (HERE/'source.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)

if __name__=='__main__': main()
