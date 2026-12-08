"""One-time, buyer-separated and temporally held calibration for the native student's extra source slates."""
from collections.abc import Mapping
from pathlib import Path
import hashlib
import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from .. import validation
from .aggregate import FORMS,prepare,log_targets,label_loss,select_recipe_chunked

CLASS_NAMES=('low','mixed','high')
BOUNDARIES=(.25,.80)
ARCHIVE=Path(__file__).resolve().parents[3]/'.cache/target040/baseline.zip'

def _sha(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()

def extra_split(buyer_ids,feed_ids,timestamps,random_probability,*,eligible=None,max_feeds=65536,seed=512137):
    """Return one role per packed source slate: -1 excluded, 0 calibration, 1 later control."""
    buyer,feed,ts,p=map(np.asarray,(buyer_ids,feed_ids,timestamps,random_probability))
    if buyer.ndim!=1 or any(v.shape!=buyer.shape for v in (feed,ts,p)):raise ValueError('Mismatched feed metadata')
    valid=np.ones(len(buyer),bool) if eligible is None else np.asarray(eligible)
    if valid.dtype.kind!='b' or valid.shape!=buyer.shape:raise ValueError('eligible must be a boolean feed mask')
    if not np.isfinite(p[valid]).all() or np.any((p[valid]<0)|(p[valid]>1)) or not np.isfinite(ts[valid]).all():raise ValueError('Invalid probability or timestamp')
    if len(np.unique(feed[valid]))!=valid.sum():raise ValueError('Feed IDs must be unique')
    if not isinstance(max_feeds,(int,np.integer)) or max_feeds<2:raise ValueError('Invalid calibration sample cap')
    classes=np.digitize(p,BOUNDARIES)
    ids=np.flatnonzero(valid)
    if len(ids)>max_feeds:
        counts=np.bincount(classes[ids],minlength=3)
        share=max_feeds*counts/len(ids);quota=np.floor(share).astype('i8')
        quota[np.argsort(quota-share,kind='stable')[:max_feeds-quota.sum()]]+=1
        rng=np.random.default_rng(seed)
        take=[]
        for k,q in enumerate(quota):
            pocket=ids[classes[ids]==k]
            pocket=pocket[np.argsort(feed[pocket],kind='stable')]
            if q:take.append(rng.choice(pocket,q,replace=False))
        ids=np.sort(np.concatenate(take))
    if len(ids)<2:raise ValueError('At least two eligible slates are needed')
    times=np.unique(ts[ids])
    if len(times)<2:raise ValueError('No distinct dates for chronological control')
    split_at=int(.65*len(ids))
    boundary=max(times[1],np.partition(ts[ids],split_at)[split_at])
    late=ts[ids]>=boundary
    forbidden=buyer[ids[late]];belongs=np.isin(buyer[ids],forbidden[forbidden>0])
    role=np.full(len(buyer),-1,'i1');role[ids[~late&~belongs]]=0;role[ids[late]]=1
    if not (role==0).any() or not (role==1).any():raise ValueError('No buyer-disjoint chronological calibration/control')
    rec={'eligible_slates':int(valid.sum()),'sampled_slates':len(ids),'crossing_early_slates_removed':int((~late&belongs).sum()),
         'timestamp_cut':float(boundary),'seed':int(seed),'class_thresholds':list(BOUNDARIES),'time_split':'early 65% / later 35%; crossing known buyers retained only in control',
         'class_counts':{},'role_feed_id_sha256':{}}
    for key,v in [('calibration',0),('control',1)]:
        rec['class_counts'][key]=dict(zip(CLASS_NAMES,np.bincount(classes[role==v],minlength=3).astype(int).tolist()))
        rec['role_feed_id_sha256'][key]=_sha(np.sort(feed[role==v]))
    return role,rec

def _blocks(ids,n,off,batch):
    for i in range(0,len(ids),batch):
        f=ids[i:i+batch];m=n[f];local=m.cumsum()-m;g=np.repeat(np.arange(len(m)),m)
        yield f,m,g,local,off[f][g]+np.arange(int(m.sum()))-local[g]

def _stats(nll,ndcg,selected):
    active=selected&np.isfinite(nll[0])
    if not selected.any():return None
    return {'feeds':int(selected.sum()),'clicked_feeds':int(active.sum()),
            'nll':nll[:,active].mean(1).tolist() if active.any() else [None]*len(nll),
            'ndcg':ndcg[:,selected].mean(1).tolist()}

def _pair_ci(nll,ndcg,buyers,feeds,names,seed,replicates):
    # Reuse identical buyer-resampling draws for all methods and both controls.
    groups=np.where(buyers>0,buyers,-1-feeds.astype('i8'))
    _,ix=np.unique(groups,return_inverse=True)
    count=np.bincount(ix);act=np.isfinite(nll[0])
    nclick=np.bincount(ix[act],minlength=len(count))
    if not nclick.sum():return {}
    qa=np.column_stack([np.bincount(ix[act],weights=a[act],minlength=len(count)) for a in nll])
    qb=np.column_stack([np.bincount(ix,weights=a,minlength=len(count)) for a in ndcg])
    mat=np.column_stack([qa,qb,nclick,count])
    rng=np.random.default_rng(seed);K=len(count);blocks=[]
    for j in range(0,replicates,32):
        size=min(32,replicates-j)
        drawings=rng.integers(K,size=(size,K))
        tally=np.bincount((drawings+K*np.arange(size)[:,None]).ravel(),minlength=size*K).reshape(size,K)
        out=tally@mat;ok=out[:,-2]>0
        if ok.any():blocks.append(np.column_stack([out[ok,:len(names)]/out[ok,-2,None],
                                                  out[ok,len(names):2*len(names)]/out[ok,-1,None]]))
    sims=np.vstack(blocks);means=np.r_[qa.sum(0)/nclick.sum(),qb.sum(0)/count.sum()]
    result={}
    for s,method in enumerate(names):
        result[method]={}
        for ref in ('raw_logits_T1','z_logits_T1'):
            i=names.index(ref)
            delta=np.column_stack([sims[:,s]-sims[:,i],sims[:,s+len(names)]-sims[:,i+len(names)]])
            ci=np.quantile(delta,[.025,.975],axis=0)
            result[method][ref]={'delta_nll':float(means[s]-means[i]),'nll_ci95':ci[:,0].tolist(),
                                 'delta_ndcg':float(means[s+len(names)]-means[i+len(names)]),'ndcg_ci95':ci[:,1].tolist()}
    return result

def choose_extra_recipe(teachers,offsets,clicks,buyer_ids,feed_ids,timestamps,random_probability,*,eligible=None,
                        weights=None,max_feeds=65536,seed=512137,feed_batch=768,bootstrap=1000,organizer_archive=ARCHIVE):
    """Choose one recipe from early source only. All arguments are CPU arrays in the same packed order.

    teachers is either a mapping name -> flat logits or [members,rows]; weights
    are [members,slates] in the same order, or a mapping of per-member weights.
    offsets begins at 0 and includes the end row. eligible is the caller's extra
    slate mask when the arrays cover a larger roster. The result is a JSON-safe
    dict: recipe, split, fit, waves, control_paired_ci, official_scorer_sha256.
    Each wave has pooled and low/mixed/high random-probability class metrics.
    """
    member_names=list(teachers) if isinstance(teachers,Mapping) else [f'member_{i}' for i in range(len(teachers))]
    values=list(teachers.values()) if isinstance(teachers,Mapping) else list(teachers)
    offsets=np.asarray(offsets);n=np.diff(offsets).astype('i8')
    if offsets.ndim!=1 or offsets.dtype.kind not in 'ui' or offsets[0]!=0 or (n<=0).any() or len(clicks)!=offsets[-1]:
        raise ValueError('Offsets must cover every complete slate')
    if not len(values) or any(np.ndim(v)!=1 or len(v)!=offsets[-1] for v in values):raise ValueError('Logit length or teacher shape mismatch')
    if len(n)!=len(buyer_ids) or not isinstance(bootstrap,(int,np.integer)) or bootstrap<32:raise ValueError('Bad metadata or too few bootstrap replicates')
    if isinstance(weights,Mapping):
        if set(weights)!=set(member_names):raise ValueError('Teacher and weight names differ')
        weights=np.stack([np.broadcast_to(weights[name],(len(n),)) for name in member_names])
    ww=None if weights is None else np.broadcast_to(np.asarray(weights),(len(values),len(n)))
    role,receipt=extra_split(buyer_ids,feed_ids,timestamps,random_probability,eligible=eligible,max_feeds=max_feeds,seed=seed)
    classes=np.digitize(random_probability,BOUNDARIES)
    fitids=np.flatnonzero(role==0);ids=np.flatnonzero(role>=0)
    active_by_class=np.zeros(3,'i8')
    for f,m,g,local,rows in _blocks(fitids,n,offsets,feed_batch):
        y=np.asarray(clicks[rows])
        if not np.isin(y,[0,1]).all():raise ValueError('Expected binary source clicks')
        active_by_class+=np.bincount(classes[f][np.add.reduceat(y.astype('i8'),local)>0],minlength=3)
    # Equal weight to each observed randomization class; equal weight to each clicked feed inside a class.
    class_weight=np.divide(1.,active_by_class,out=np.zeros(3),where=active_by_class>0)
    fit=select_recipe_chunked(values,n,clicks,fitids,weights=ww,feed_weights=class_weight[classes],feed_batch=feed_batch)
    recipe={'form':fit['form'],'temperature':fit['temperature']}
    candidates={k:{'form':k,'temperature':fit['trials'][k]['temperature']} for k in FORMS}
    candidates.update({k+'_T1':{'form':k,'temperature':1.} for k in ('raw_logits','z_logits')})
    names=list(candidates);nll=np.full((len(names),len(n)),np.nan);ndcg=np.zeros_like(nll)
    official,signature=validation.organizer_scorer(Path(organizer_archive))
    fi=np.asarray(feed_ids)
    for f,m,g,local,rows in _blocks(ids,n,offsets,feed_batch):
        y=np.asarray(clicks[rows])
        block=prepare(np.stack([v[rows] for v in values]),m,None if ww is None else ww[:,f])
        for j,(key,chosen) in enumerate(candidates.items()):
            v=log_targets(block,**chosen)
            nll[j,f]=label_loss(v,y,local)
            out=(v-(np.add.reduceat(v,local)/m)[g]).astype('f4')
            per=ndcg_per_feed(out,y,local,m);ndcg[j,f]=per
            if key==recipe['form']:
                frame=pl.DataFrame({'feed_id':fi[f][g],'score':out,'target':y})
                check=official(frame)
                if int(check['groups'])!=len(f) or abs(float(check['ndcg'])-per.mean())>1e-10:raise ValueError('Official source NDCG mismatch')
    waves={};pairs={}
    for name,r in [('calibration',0),('control',1)]:
        waves[name]={}
        for i,k in enumerate(('all',*CLASS_NAMES)):
            mask=(role==r) if i==0 else (role==r)&(classes==i-1)
            agg=_stats(nll,ndcg,mask)
            if agg is None:
                waves[name][k]=None;continue
            waves[name][k]={'feeds':agg['feeds'],'clicked_feeds':agg['clicked_feeds'],
                            'methods':{v:{'nll':agg['nll'][a],'ndcg':agg['ndcg'][a]} for a,v in enumerate(names)}}
            if name=='control':
                pairs[k]=_pair_ci(nll[:,mask],ndcg[:,mask],np.asarray(buyer_ids)[mask],fi[mask],names,seed,bootstrap)
    return {'recipe':recipe,'members':member_names,'split':receipt,'fit':fit,'waves':waves,'control_paired_ci':pairs,
            'selection':'Mean equally weighted per-clicked-slate NLL across present randomization classes in chronological calibration only',
            'official_scorer_sha256':signature,'bootstrap_replicates':int(bootstrap)}
