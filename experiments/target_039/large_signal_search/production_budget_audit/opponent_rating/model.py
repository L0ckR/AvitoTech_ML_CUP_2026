"""Full-choice Luce fit, diagonal first update and isolated-ID controls on the same menus."""
import argparse
import json
import time

import numpy as np

from .native import lib,ptr
from .stage import HERE,W,NB,load,save

PRECISION=3.
FIELDS=('f','uid','time','size','cell','y','chosen','off','item','strata')


def fit_null(d):
    chosen=np.array(d['chosen'],'i2');off=d['off'];cell=d['cell']
    observed=np.bincount(cell[off[:-1]+chosen],minlength=NB)
    rng=np.random.default_rng(431219)
    groups=d['strata'];sorted0=np.argsort(groups,kind='stable');splits=np.flatnonzero(np.diff(groups[sorted0]))+1
    chunks=np.split(sorted0,splits)
    for r in range(12):
        pair=np.concatenate([rng.permutation(chunk)[:len(chunk)//2*2] for chunk in chunks if len(chunk)>1]).astype('i4')
        lib().swaps(len(pair)//2,*ptr(pair,off,cell,chosen),230099+r)
    replay=np.bincount(cell[off[:-1]+chosen],minlength=NB)
    np.testing.assert_array_equal(replay,observed)
    return chosen


def catalog(data,fit,name):
    upper=max(int(d['item'].max()) for d in data.values())
    count=np.zeros(upper+1,'i4')
    for k in fit:
        c=np.bincount(data[k]['item'],minlength=upper+1);count+=c.astype('i4');del c
    good=np.flatnonzero(count>=2).astype('i4');good=good[good>0];terms=np.r_[np.int32(0),good]
    degrees=count[terms].astype('i4');degrees[0]=0;del count
    imap=np.zeros(upper+1,'i4');imap[good]=np.arange(1,len(terms),dtype='i4')
    for k,d in data.items():
        dest=np.lib.format.open_memmap(W/(name+'-idx-'+k+'.npy'),mode='w+',dtype='i4',shape=d['item'].shape)
        for j in range(0,len(dest),2_000_000):
            sl=slice(j,j+2_000_000);dest[sl]=imap[d['item'][sl]]
        dest.flush();d['idx']=dest
    np.save(W/(name+'-terms.npy'),terms);np.save(W/(name+'-degrees.npy'),degrees)
    return terms,degrees


def choices(data,fit,field,dim,arm):
    winners=np.zeros(dim,'f8')
    for k in fit:
        d=data[k];y=d[arm];items=d[field][d['off'][:-1]+y]
        winners+=np.bincount(items,minlength=dim)
    return winners


def moments(data,fit,field,theta,independent=False):
    w=np.exp(theta);v=np.zeros_like(theta);e=np.zeros_like(theta);is_id=int(field=='idx')
    for k in fit:
        d=data[k];off=d['off'];idx=d[field];base=d.get('prior',np.zeros(1,'f4'))
        lib().moments(len(off)-1,len(w),int(independent),is_id,is_id,*ptr(off,idx,base,w,e,v))
    return e,v


def optimize(data,fit,field,wins,initial,name,independent=False,zero_mom=None):
    # An exact listwise gradient and a conservative diagonal upper bound on its curvature.
    b=initial.copy();traces=[];first=None
    for step in range(180 if field=='cell' else 30):
        before=time.monotonic()
        e,v=zero_mom if step==0 and zero_mom is not None else moments(data,fit,field,b,independent)
        grad=wins-e-PRECISION*b
        if field=='idx':grad[0]=0.
        if step==0:
            first=grad/(v+PRECISION)
            if field=='idx':first[0]=0.
            else:active=e>0
        limit=v if independent else e
        update=grad/(limit+PRECISION);maxupdate=float(abs(update).max())
        traces.append(dict(iteration=step,max_update=maxupdate,gradient_rms=float(np.sqrt(np.mean(grad**2))),elapsed=time.monotonic()-before))
        if step in (0,3,7,15,29,59,119,179):print(name,step,'max',maxupdate,'rmsg',traces[-1]['gradient_rms'],'sec',traces[-1]['elapsed'],flush=True)
        if maxupdate<.00025:break
        b+=np.clip(update,-.85,.85)
        if field=='cell':
            # Menus never cross length buckets. Re-centering each occupied block
            # leaves every probability unchanged and minimizes its constant-mode L2.
            for block in range(8):
                sl=slice(block*25*8*64,(block+1)*25*8*64);occupied=active[sl]
                if np.any(occupied): b[sl][occupied]-=b[sl][occupied].mean()
    return b,first,traces


def compare(data,k,arms,degrees):
    d=data[k];res={}
    for key,theta in arms.items():
        out=np.zeros((len(d['size']),10),'f8')
        lib().metrics(len(out),*ptr(d['off'],d['idx'],d['cell'],d['chosen'],d['prior'],theta,degrees,out))
        single={}
        for name,col in [('both_repeated',1),('same_cat_similar_degree_propensity',4)]:
            ok=out[:,col+2]>0
            single[name]=dict(menus=int(ok.sum()),pairs=int(out[:,col+2].sum()),
                 mean_menu_accuracy=float(np.mean(out[ok,col]/out[ok,col+2])),
                 mean_menu_id_only_accuracy=float(np.mean(out[ok,col+1]/out[ok,col+2])))
        res[key]=dict(nll=float(out[:,0].mean()),positive_repeated=int(out[:,7].sum()),**single)
    return res


def run(scope):
    data={k:load(k,FIELDS) for k in ('train','hold')};fit=['train'] if scope=='early' else ['train','hold']
    for k,d in data.items():
        pp=W/(k+'-sham.npy')
        if not pp.exists() or np.load(pp,mmap_mode='r').shape!=d['chosen'].shape:np.save(pp,fit_null(d))
        d['sham']=np.load(pp)
    terms,degrees=catalog(data,fit,scope)
    print(scope,'supported',len(terms)-1,flush=True)
    cellwin=choices(data,fit,'cell',NB,'chosen')
    eta,_,nulltrace=optimize(data,fit,'cell',cellwin,np.zeros(NB),'nuisance '+scope)
    w=np.exp(eta)
    for k,d in data.items():
        prior=np.empty(len(d['cell']),'f4')
        lib().probabilities(len(d['size']),*ptr(d['off'],d['cell'],w,prior))
        assert np.max(np.abs(np.add.reduceat(prior.astype('f8'),d['off'][:-1])-1))<1e-6
        d['prior']=prior
    zero=np.zeros(len(terms),'f8');z0=moments(data,fit,'idx',zero);theta={'base':zero};trace={'nuisance':nulltrace}
    win=choices(data,fit,'idx',len(terms),'chosen')
    sw=choices(data,fit,'idx',len(terms),'sham')
    for name,counts,isolated in [('joint',win,False),('isolated',win,True),('sham',sw,False),('sham_isolated',sw,True)]:
        b,first,tr=optimize(data,fit,'idx',counts,zero,scope+' '+name,independent=isolated,zero_mom=z0)
        theta[name]=b;trace[name]=tr
        if name=='joint':theta['one_step']=first
        elif name=='isolated':np.testing.assert_array_equal(first,theta['one_step'])
        np.save(W/f'{scope}-{name}.npy',b.astype('f4'))
    theta['observed_expected']=np.log((win+PRECISION)/(z0[0]+PRECISION));theta['observed_expected'][0]=0.
    np.save(W/f'{scope}-observed_expected.npy',theta['observed_expected'].astype('f4'))
    np.save(W/f'{scope}-one_step.npy',theta['one_step'].astype('f4'))
    counts=dict(scope=scope,active=len(terms)-1,exposures={k:int((d['idx']>0).sum()) for k,d in data.items()},
        nmenus={k:len(data[k]['size']) for k in fit},null_changed_cases={k:int((d['sham']!=d['chosen']).sum()) for k,d in data.items()},
        penalty=PRECISION,trace=trace)
    if scope=='early':counts['later_unseen_buyers']=compare(data,'hold',theta,degrees)
    save(HERE/f'{scope}.json',counts)
    print(scope,'finished',counts.get('later_unseen_buyers',''),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scope',choices=['early','full']);run(p.parse_args().scope)
