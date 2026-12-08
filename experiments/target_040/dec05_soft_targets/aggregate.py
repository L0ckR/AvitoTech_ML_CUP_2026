"""Calibrate soft labels from explicitly selected source slates and write chunkwise teacher logits."""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

FORMS=('raw_logits','z_logits','raw_prob','z_prob')

def prepare(teachers,sizes,weights=None):
    sizes=np.asarray(sizes,dtype='i8')
    data=np.asarray(teachers,dtype='f8')
    if not len(sizes) or (sizes<=0).any() or data.ndim!=2 or data.shape[1]!=sizes.sum() or not np.isfinite(data).all():
        raise ValueError('Teacher columns must cover whole, non-empty slates with finite values')
    off=sizes.cumsum()-sizes;g=np.repeat(np.arange(len(sizes)),sizes)
    w=np.ones((len(data),len(sizes)),'f8') if weights is None else np.broadcast_to(np.asarray(weights,'f8'),(len(data),len(sizes)))
    if not np.isfinite(w).all() or (w<0).any() or (w.sum(0)<=0).any():raise ValueError('Invalid per-teacher slate weights')
    w=w/w.sum(0)
    raw=data-(np.add.reduceat(data,off,axis=1)/sizes)[...,g]
    std=np.sqrt(np.add.reduceat(raw*raw,off,axis=1)/sizes).clip(1e-5)
    z=(raw/std[...,g]).clip(-6,6)
    return raw,z,w,g,off

def _logsoftmax(x,g,off):
    s=x-np.maximum.reduceat(x,off,axis=-1)[...,g]
    return s-np.log(np.add.reduceat(np.exp(s),off,axis=-1))[...,g]

def log_targets(block,form,temperature):
    if form not in FORMS or not np.isfinite(temperature) or temperature<=0:raise ValueError('Invalid aggregation recipe')
    raw,z,weight,g,off=block
    x=raw if form.startswith('raw_') else z
    if form.endswith('_logits'):
        return _logsoftmax((x*weight[:,g]).sum(0)/temperature,g,off)
    logp=_logsoftmax(x/temperature,g,off)
    # Zero confidence on a teacher is supported as long as each slate has positive aggregate weight.
    logw=np.full_like(weight,-np.inf)
    np.log(weight,where=weight>0,out=logw)
    return np.logaddexp.reduce(logp+logw[:,g],axis=0)

def label_loss(logp,clicks,off):
    clicks=np.asarray(clicks)
    if clicks.shape!=logp.shape or not np.isin(clicks,[0,1]).all():raise ValueError('Expected aligned binary clicks')
    k=np.add.reduceat(clicks.astype('f8'),off)
    return np.divide(np.add.reduceat(-logp*clicks,off),k,out=np.full(len(off),np.nan),where=k>0)

def select_recipe(teachers,sizes,clicks,*,weights=None):
    """Fit on the caller's calibration rows only. Pass finite train logits as [teachers,rows], and optional weights [teachers,slates]."""
    block=prepare(teachers,sizes,weights)
    labels=np.asarray(clicks)
    if labels.ndim!=1 or len(labels)!=len(block[3]) or not np.isin(labels,[0,1]).all():raise ValueError('Calibration labels differ from the selected rows')
    k=np.add.reduceat(labels.astype('f8'),block[-1]);active=(k>0)
    if not active.any():raise ValueError('Calibration has no clicked slates')
    clicked=np.flatnonzero(labels)
    mass=1./k[block[3][clicked]]/active.sum()
    trials={}
    for form in FORMS:
        def cost(lt):
            lp=log_targets(block,form,float(np.exp(lt)))
            return float(-mass@lp[clicked])
        result=minimize_scalar(cost,bounds=np.log([.20,4.]),method='bounded',options={'xatol':3e-4})
        if not result.success:raise RuntimeError('Source calibration failed')
        trials[form]={'temperature':float(np.exp(result.x)),'fit_nll':float(result.fun),'fit_nll_at_T1':cost(0.)}
    chosen=min(trials,key=lambda name:trials[name]['fit_nll'])
    return {'form':chosen,'temperature':trials[chosen]['temperature'],'fit_nll':trials[chosen]['fit_nll'],'trials':trials}

def iter_logits(teachers,sizes,recipe,*,weights=None,feed_batch=1024):
    """Yield (row slice, centered float32 logits). Each teacher is any sliceable array, including .npy mmap."""
    n=np.asarray(sizes,dtype='i8')
    if n.ndim!=1 or not len(n) or (n<=0).any() or feed_batch<=0:raise ValueError('Bad slate sizes or batch size')
    off=np.r_[0,n.cumsum()]
    if not len(teachers) or any(t.ndim!=1 or len(t)!=off[-1] for t in teachers):raise ValueError('Different teacher row layouts')
    ww=None if weights is None else np.broadcast_to(np.asarray(weights),(len(teachers),len(n)))
    for i in range(0,len(n),feed_batch):
        j=min(i+feed_batch,len(n));rows=slice(int(off[i]),int(off[j]));m=n[i:j]
        block=prepare(np.stack([v[rows] for v in teachers]),m,None if ww is None else ww[:,i:j])
        s=log_targets(block,recipe['form'],recipe['temperature'])
        s-=(np.add.reduceat(s,block[-1])/m)[block[-2]]
        yield rows,s.astype('f4')

def write_logits(destination,teachers,sizes,recipe,*,weights=None,feed_batch=1024):
    """Write .npy teacher logits suitable for the existing native student, which applies exactly one softmax."""
    path=Path(destination);pending=path.with_name(path.name+'.pending.npy')
    if path.exists():raise FileExistsError(path)
    out=np.lib.format.open_memmap(pending,mode='w+',dtype='f4',shape=(int(np.sum(sizes)),))
    for rows,vals in iter_logits(teachers,sizes,recipe,weights=weights,feed_batch=feed_batch):out[rows]=vals
    del out
    pending.replace(path)

def select_recipe_chunked(teachers,sizes,clicks,calibration_feeds,*,weights=None,label_offsets=None,feed_weights=None,feed_batch=768):
    """Fit on separate whole slates while loading at most feed_batch slates at once.

    calibration_feeds indexes the packed teacher roster. Each teacher is one
    sliceable flat array in that roster's candidate order. If clicks is on
    another flat table, supply for every roster slate its first row in clicks
    as label_offsets. Only the explicitly selected slate labels are accessed.
    """
    n=np.asarray(sizes,dtype='i8')
    ids=np.asarray(calibration_feeds)
    if n.ndim!=1 or not len(n) or (n<=0).any() or feed_batch<=0:raise ValueError('Bad source slate sizes')
    if ids.ndim!=1 or ids.dtype.kind not in 'ui' or not len(ids) or len(np.unique(ids))!=len(ids) or np.any((ids<0)|(ids>=len(n))):
        raise ValueError('Calibration needs distinct valid roster offsets')
    starts=n.cumsum()-n
    if not len(teachers) or any(t.ndim!=1 or len(t)!=n.sum() for t in teachers):raise ValueError('Different teacher row layouts')
    lab=starts if label_offsets is None else np.asarray(label_offsets)
    if lab.shape!=(len(n),) or lab.dtype.kind not in 'ui' or (lab[ids]<0).any() or np.max(lab[ids]+n[ids])>len(clicks):raise ValueError('Invalid source-label offsets')
    ww=None if weights is None else np.broadcast_to(np.asarray(weights),(len(teachers),len(n)))
    fw=np.ones(len(n),'f8') if feed_weights is None else np.asarray(feed_weights,'f8')
    if fw.shape!=n.shape or not np.isfinite(fw[ids]).all() or (fw[ids]<0).any():raise ValueError('Invalid source-slate weights')
    def pass_nll(grid):
        sums={form:np.zeros(len(ts),'f8') for form,ts in grid.items()}
        active_total=0;weight_total=0.
        for begin in range(0,len(ids),feed_batch):
            pick=ids[begin:begin+feed_batch]
            m=n[pick];local=m.cumsum()-m;g=np.repeat(np.arange(len(m)),m)
            pos=np.arange(int(m.sum()))-local[g]
            rows=starts[pick][g]+pos
            y=np.asarray(clicks[lab[pick][g]+pos])
            if not np.isin(y,[0,1]).all():raise ValueError('Expected binary source clicks')
            counts=np.add.reduceat(y.astype('f8'),local)
            clicked=np.flatnonzero(y)
            if not len(clicked):continue
            mass=fw[pick][g[clicked]]/counts[g[clicked]]
            weight_total+=float(fw[pick][counts>0].sum())
            active_total+=int((counts>0).sum())
            block=prepare(np.stack([v[rows] for v in teachers]),m,None if ww is None else ww[:,pick])
            for form,ts in grid.items():
                for j,temp in enumerate(ts):
                    sums[form][j]-=mass@log_targets(block,form,temp)[clicked]
        if not (active_total and weight_total):raise ValueError('No weighted clicked calibration slates')
        return {key:v/weight_total for key,v in sums.items()},active_total
    coarse=np.sort(np.unique(np.r_[np.geomspace(.20,4.,13),1.]))
    curves,active=pass_nll({form:coarse for form in FORMS})
    refined={}
    for form,values in curves.items():
        best=int(values.argmin());temp=coarse[best]
        if 0<best<len(coarse)-1:
            sl=slice(best-1,best+2)
            a,b,_=np.polyfit(np.log(coarse[sl]),values[sl],2)
            if a>0:temp=float(np.clip(np.exp(-b/(2*a)),coarse[best-1],coarse[best+1]))
        refined[form]=[temp]
    fine,_=pass_nll(refined)
    trials={}
    for form in FORMS:
        b=int(curves[form].argmin())
        choice=min((float(curves[form][b]),float(coarse[b])),(float(fine[form][0]),float(refined[form][0])))
        trials[form]={'temperature':choice[1],'fit_nll':choice[0],'fit_nll_at_T1':float(curves[form][coarse==1.][0])}
    winner=min(trials,key=lambda t:trials[t]['fit_nll'])
    return {'form':winner,'temperature':trials[winner]['temperature'],'fit_nll':trials[winner]['fit_nll'],
            'trials':trials,'calibration_feeds':len(ids),'clicked_feeds':active,'calibration_rows':int(n[ids].sum())}
