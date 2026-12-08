"""Distil our historical position-only teacher and calibrate an empirical permutation mixture."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from scipy.special import expit

from .domain import HERE,PARAMS,basis,statistics,posterior,stratum
from ..sequential_transducer.data import ROOT
from ...position_permutation.score import HERE as TEACHER,SCORES

CUT=1789603200
SEED=924197


class Unlabelled:
    def __init__(self,part):
        self.part=part;self.split='train'
        for field in ('x','rank2','cat','feed','offset','size','pos','idx','uid','timestamp'):
            setattr(self,field,np.load(ROOT/'train'/f'{part:03}'/(field+'.npy'),mmap_mode='r'))
    def __len__(self): return len(self.feed)


def fork(uid):
    return ((uid.astype('u8')*np.uint64(11400714819323198485))>>np.uint64(32))%5


def distill(files):
    gram=None; cross=None; nrow=0; nfeed=0
    rng=np.random.default_rng(SEED)
    for j,meta in enumerate(files):
        sh=Unlabelled(int(meta['input'].split('-')[1]))
        t=pl.read_parquet(SCORES/meta['output']).filter((pl.col('user_id')>0)&(pl.col('timestamp')<CUT))
        u=t['user_id'].to_numpy();t=t.filter(pl.Series(fork(u)<2))
        lookup={int(f):a for a,f in enumerate(sh.feed)}
        rr=[];gg=[];yy=[]
        for feed,rank in t.select('feed_id','rank2').iter_rows():
            g=lookup[feed];n=sh.size[g];off=sh.offset[g]
            assert n==len(rank)
            chosen=rng.choice(n,size=min(12,int(n)),replace=False)
            order=np.argsort(sh.pos[off:off+n],kind='stable')
            rr.extend(off+order[chosen]);gg.extend([g]*len(chosen))
            yy.extend(np.asarray(rank)[chosen]/(2*n)-.5)
        rr=np.asarray(rr);gg=np.asarray(gg);y=np.asarray(yy)
        phi=basis(sh,rr,gg)
        category=np.clip(sh.cat[rr].astype('i4')+1,0,64)
        full=np.column_stack((phi,category[:,None]==np.arange(65))).astype('f8')
        if gram is None:
            gram=np.zeros((full.shape[1],full.shape[1]));cross=np.zeros(full.shape[1])
        gram+=full.T@full;cross+=full.T@y;nrow+=len(y); nfeed+=len(t)
    coef=np.linalg.solve(gram+np.eye(len(cross))*nrow*.0003,cross)
    return dict(weights=coef[:-65].tolist(),categories=coef[-65:].tolist(),teacher_menus=nfeed,sampled_candidates=nrow)


def mix_fit(observed,perm):
    mu0=float(perm.mean());sd0=max(.75,min(1.25,float(perm.std())))
    pi=.18;mu1=max(.4,observed.mean()/.82);sd1=max(.8,observed.std())
    for _ in range(150):
        l0=np.log(pi/sd0)-.5*((observed-mu0)/sd0)**2
        l1=np.log((1-pi)/sd1)-.5*((observed-mu1)/sd1)**2
        p=expit(l0-l1); weight=1-p
        newpi=np.clip(p.mean(),.005,.85)
        newm=np.clip(np.average(observed,weights=weight),mu0+.22,14.)
        news=np.clip(np.sqrt(np.average((observed-newm)**2,weights=weight)),.6,5)
        if max(abs(newpi-pi),abs(newm-mu1),abs(news-sd1))<1e-6:
            pi,mu1,sd1=newpi,newm,news;break
        pi,mu1,sd1=newpi,newm,news
    return [float(i) for i in (pi,mu0,sd0,mu1,sd1)]


def main():
    manifest=json.loads((TEACHER/'scoring.json').read_text())
    files=manifest['files']
    proxy=distill(files[:12])
    rows=[]
    frozen=pl.read_parquet(TEACHER/'per_feed.parquet',columns=['feed_id','rho','informative'])
    exact=dict(zip(frozen['feed_id'].to_list(),frozen['rho'].to_list()))
    for meta in files[12:36]:
        part=int(meta['input'].split('-')[1]);sh=Unlabelled(part)
        z,gap,valid,null=statistics(sh,proxy,n_null=3)
        fold=fork(sh.uid)
        mask=valid&(sh.uid>0)&(sh.timestamp>=CUT)&(fold>=2)
        # Group 2+3 estimates the mixture. Group 4 is only for verification.
        keep=np.where(mask)[0]
        full=np.array([exact.get(int(f),np.nan)*np.sqrt(n-1) for f,n in zip(sh.feed[keep],sh.size[keep])])
        rows.append(np.column_stack((fold[keep],sh.size[keep],gap[keep],z[keep],null[keep],full)))
    data=np.concatenate(rows)
    fold,n,gap,z=data[:,:4].T
    null=data[:,4:7]
    strata=stratum(n,gap)
    fit=fold<4
    groups=[];sources=[]
    for j in range(16):
        local=fit&(strata==j)
        if local.sum()<120:
            local=fit&(strata//4==j//4)
            src='length_pool'
        else: src='separate'
        groups.append(mix_fit(z[local],null[local]));sources.append(dict(stratum=j,mode=src,n=int(local.sum())))
    result=dict(version=1,teacher_sha256=manifest['model_sha256'],proxy=proxy,mixture=groups,
        min_length=50,position_null='Tied Spearman * sqrt(n-1), empirical mean and variance from three independent within-slate permutations; ordered component fitted by EM.',
        fit_source=dict(cut=CUT,distillation_shards=12,calibration_shards=24,calibration_menus=int(fit.sum()),
        calibration_strata=sources,buyer_groups='known buyers, hash 0/1 earlier proxy, 2/3 later mixture, 4 later audit'))
    PARAMS.write_text(json.dumps(result,indent=2)+'\n')
    held=~fit
    p=posterior(z[held],strata[held],groups)
    mask=held&np.isfinite(data[:,-1])
    stats=dict(eligible_calibration=int(fit.sum()),held=int(held.sum()),held_with_old_full_teacher=int(mask.sum()),
        archived_teacher_z_correlation=float(np.corrcoef(z[mask],data[mask,-1])[0,1]),
        observed_z_mean=float(z[held].mean()),permuted_z_mean=float(null[held].mean()),permuted_z_sd=float(null[held].std()),
        observed_more_ordered_than_permutation=float(((z[held,None]>null[held])+.5*(z[held,None]==null[held])).mean()),
        soft_exploration_mean=float(p.mean()),posterior_over_half=int((p>.5).sum()),posterior_over_nine_tenths=int((p>.9).sum()))
    (HERE/'domain-mixture-audit.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats,flush=True)

if __name__=='__main__':main()
