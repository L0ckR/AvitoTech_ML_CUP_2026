import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from ..run import bt,pairs,judge,permute
from ...full_list_sampling.data import WORK as SAMPLE
from ...all_shards_boost.stage import PARTS,WORK as FEATURES
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import components,FIT_END,TUNE_END
from ...full_list_sampling.evaluate import key_check

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-all-shards-transport')
COLS=[0,1,2,3,4,10,11,14,16,24]
NSEED=217541


def input_phi(x,knots):
    score=[]
    for j,col in enumerate(COLS):
        values,idx,n=np.unique(knots[:,j],return_index=True,return_counts=True)
        mid=(idx+(n-1)*.5)/(len(knots)-1)
        score.append(np.interp(x[:,col],values,mid).astype('f4'))
    s=np.column_stack(score)
    return np.column_stack((s,s*s,s[:,0]*s[:,5],s[:,1]*s[:,4],s[:,5]*s[:,6],s[:,5]*s[:,7]))


def sorted_sample(x,ix,knots):
    valid=ix>=0
    mapped=np.zeros((len(ix),ix.shape[1],2*len(COLS)+4),'f4')
    mapped[valid]=input_phi(x[ix[valid]],knots)
    return mapped


def negative_mass(neg,valid):
    near=np.minimum(3,neg)
    far=((neg-near)/np.maximum(1,np.minimum(4,neg-near))/neg)[:,None]
    return np.where(np.arange(7)<3,1/neg[:,None],far)*valid


def main():
    WORK.mkdir(exist_ok=True)
    raw,fit,_,_,_=baselines();key_check(raw,'val')
    f,t,u=[raw[k].to_numpy() for k in ('feed_id','timestamp','user_id')]
    st,n=components(f);cut=int(np.sort(t[st][fit[st]])[fit[st].sum()*2//3])
    calib=fit&(t>=cut); adapt=fit&(t<cut)&~np.isin(u,u[calib&(u>0)])
    xv=np.load(FEATURES/'val/x.npy',mmap_mode='r')
    setup={};sample=[]
    for name in ('old','added'):
        with np.load(SAMPLE/(name+'.npz')) as b:
            keep=b['valid']; ix=b['idx'][keep];neg=b['neg'][keep];sz=b['n'][keep];feed=b['feed'][keep]
        with np.load(PARTS[name]) as a:
            uid=a['uid'][keep]
        tab=np.load(FEATURES/name/'x.npy',mmap_mode='r')
        assert np.array_equal((ix[:,1:]>=0).sum(1),np.minimum(7,neg))
        assert np.all(ix[:,0]>=0)
        # Same buyer across different dates always belongs to the same source fold.
        fold=np.where(uid>0,uid,feed).astype('u4')
        fold ^= fold>>16; fold*=np.uint32(0x7feb352d);fold^=fold>>15;fold=(fold&1).astype('i1')
        setup[name]=(tab,ix,neg,sz,fold)
        sample.append(tab[::203,COLS])
    knots=np.quantile(np.vstack(sample),np.linspace(0,1,33),axis=0)
    vv=input_phi(xv,knots)
    l,r,m,_=pairs(raw,adapt,92311)
    h,j,vw,_=pairs(raw,calib,719993)
    sources=[];targets=[];audit={}
    for side in (0,1):
        profile=[];mass=[]
        for jname,(name,(tab,ix,neg,_,fold)) in enumerate(setup.items()):
            valid=np.flatnonzero(fold==side)
            rng=np.random.default_rng(NSEED+jname+2*side)
            take=rng.choice(valid,min(len(valid),int(np.ceil(65536*len(ix)/3144045))),replace=False)
            view=ix[take]; present=view[:,1:]>=0
            x=sorted_sample(tab,view,knots)
            profile.append((x[:,:1]-x[:,1:])[present]); mass.append(negative_mass(neg[take],present)[present])
        s=bt(np.concatenate(profile).astype(float),np.concatenate(mass))
        tar=bt((vv[l]-vv[r]).astype(float),m,s,reg=.005)
        sources.append(s);targets.append(tar)
        audit[str(side)]={k:judge((vv[h]-vv[j])@c,vw) for k,c in [('ordinary',s),('randomized',tar)]}
    diff=vv@(np.mean(targets,axis=0)-np.mean(sources,axis=0))
    np.save(WORK/'odds-shift.npy',diff.astype('f4'))
    rng=np.random.default_rng(NSEED)
    detail={}
    for name,(tab,ix,neg,sz,fold) in setup.items():
        weights=np.lib.format.open_memmap(WORK/(name+'-weights.npy'),mode='w+',dtype='f2',shape=(len(ix),7,2))
        sumw=sum2=0.;count=0; allq=[]
        for k in range(0,len(ix),16384):
            ss=slice(k,k+16384);rows=ix[ss]; valid=rows[:,1:]>=0
            x=sorted_sample(tab,rows,knots)
            cols=np.stack([c for pair in zip(sources,targets) for c in pair],axis=1).astype('f4')
            scores=x@cols
            pair=scores[:,:1]-scores[:,1:]
            opp=1-fold[ss]
            psource=expit(np.where(opp[:,None]==0,pair[:,:,0],pair[:,:,2]))
            ptarget=expit(np.where(opp[:,None]==0,pair[:,:,1],pair[:,:,3]))
            w=(ptarget[valid]/psource[valid]).clip(.25,4)
            group=np.searchsorted([23,50,119],sz[ss,None])*2+(np.arange(7)>=3)
            conf=np.minimum((psource[valid]*20).astype('i4'),19)
            sham=permute(w,conf,group[valid],rng)
            assert np.isclose(w.sum(dtype=float),sham.sum(dtype=float))
            weights[ss,:,0][valid]=w;weights[ss,:,1][valid]=sham
            sumw+=w.sum(dtype=float);sum2+=np.sum(w.astype(float)**2);count+=len(w);allq.append(w[::130])
        weights.flush()
        detail[name]=dict(feeds=len(ix),pairs=count,quantiles=np.quantile(np.concatenate(allq),[0,.1,.5,.9,.99,1]).tolist(),ess=sumw**2/(sum2*count))
        print(name,detail[name],flush=True)
    (HERE/'sources.json').write_text(json.dumps(dict(validation=audit,source=detail,cutoff=cut,adapt=int(adapt[st].sum()),
                    calib=int(calib[st].sum()),knots=knots.tolist(),ordinary=np.asarray(sources).tolist(),target=np.asarray(targets).tolist()),indent=2)+'\n')


if __name__=='__main__':main()
