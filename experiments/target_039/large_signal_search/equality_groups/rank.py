"""Does train-recovered entity membership explain choices not already captured by f2 and the incumbent?"""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.stats import rankdata

from .replication import HERE, LOW, HIGH
from ..market.graph import RAW_VAL
from ..personal_matrix.evaluate import BASE, prepare
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg
from experiments.target_039.learner.fit import FIT_END,TUNE_END
from experiments.target_039.position_permutation.refit.evaluate import official_scorer

TABLE=Path('/tmp/avito-f2-entity/ids.npz')
CONF=.60
HISTORY=128


def lookup(items,ids,groups,conf):
    loc=np.searchsorted(ids,items).clip(max=len(ids)-1)
    c=conf[loc]
    ok=(np.asarray(items)>0)&(ids[loc]==items)&(groups[loc]>0)&(c>=CONF)
    return np.where(ok,groups[loc],0),np.where(ok,c,0)


def paths():
    """Read the official whole candidate sets and the profile preceding each feed."""
    vals=['item_id','category_id','f2','target']
    hs=['history__item_id','history__category_id']
    feeds=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id','timestamp',*vals,*hs]).sort('feed_id')
    rows=feeds.select('feed_id','timestamp',*vals).explode(vals).sort('feed_id','item_id')
    hist=(feeds.select('feed_id','timestamp',*hs).explode(hs)
          .filter(pl.col('history__item_id')>0).unique(['feed_id','history__item_id'],keep='first',maintain_order=True)
          .group_by('feed_id',maintain_order=True).head(HISTORY)
          .with_columns((pl.col('feed_id').cum_count().over('feed_id')-1).alias('age')))
    return feeds,rows,hist


def enrich_group(local,base,confidence):
    labels=base.copy()
    status=(labels>0).astype(np.int8)
    mult=np.ones(len(labels),np.float32)
    for j in np.split(order:=np.argsort(local,kind='stable'),np.flatnonzero(np.diff(local[order]))+1):
        mult[j]=len(j)
        if not LOW<local[j[0]]<HIGH:
            continue
        known=base[j][base[j]>0]
        if len(known)<2:
            continue
        g,c=np.unique(known,return_counts=True)
        win=np.argmax(c)
        if c[win]>=2 and c[win]/len(known)>=.85:
            ix=j[base[j]==0]
            labels[ix]=g[win]
            status[ix]=2
    return labels,status,mult


def personalized(c,ccat,h,hcat,freq,stats_n):
    if len(h)==0: return np.zeros((len(c),10),np.float32)
    valid=(h>0)
    match=(c[:,None]==h)&(c[:,None]>0)
    count=match.sum(1)
    w=np.exp2(-np.arange(len(h),dtype=np.float32)/12)
    samecat=hcat==ccat[:,None]
    frac=count/max(valid.sum(),1)
    weighted=(match@w)/max(float(w@valid.astype(np.float32)),.1)
    rate=np.where(c>0,freq[c]/stats_n,0)
    return np.column_stack((count>0,np.log1p(count),frac,match[:,:4].sum(1)/max(min(4,len(h)),1),
              match[:,:16].sum(1)/max(min(16,len(h)),1),weighted,
              np.exp2(-np.argmax(match,axis=1)/8)*(count>0),
              (match&samecat).sum(1)/np.maximum((samecat&valid).sum(1),1),
              np.log1p(frac/(.002+rate)), np.where(c>0,(frac-rate),0))).astype(np.float32)


def features(base):
    feeds,rows,hist=paths()
    for k,expected in [('feed_id','feed'),('item_id','item'),('target','y')]:
        np.testing.assert_array_equal(rows[k],base[expected])
    with np.load(TABLE) as pack:
        ids,groups,conf=(pack[k] for k in ['ids','group','confidence'])
    assert np.all(np.diff(ids)>0)
    # Only the nonzero group label matters; compact sparse group codes for fast frequency lookup.
    uniq,groups=np.unique(np.r_[0,groups],return_inverse=True)
    assert uniq[0]==0
    groups=groups[1:].astype(np.int32)
    freq=np.bincount(groups[conf>=CONF],minlength=len(uniq)); freq[0]=0
    total=max(freq.sum(),1)
    candidate,cf=lookup(rows['item_id'].to_numpy(),ids,groups,conf)
    h,hcf=lookup(hist['history__item_id'].to_numpy(),ids,groups,conf)
    hcat=hist['history__category_id'].to_numpy().astype(int)
    age=hist['age'].to_numpy()
    th=hist['timestamp'].to_numpy()
    wave=(th>FIT_END).astype(int)+(th>TUNE_END).astype(int)
    rg=np.random.default_rng(22091)
    moved=h.copy()
    # Preserve coverage, age and category of every event plus its training-frequency band.
    bands=np.digitize(freq[h],[3,8,24,64,256,1024,4096,16000,65000,240000])
    strata=(((wave*128+hcat)*6+np.digitize(age,[1,4,16,32,64]))*12+bands)
    usable=np.flatnonzero(h>0)
    ix=usable[np.argsort(strata[usable],kind='stable')]
    for s in np.split(ix,np.flatnonzero(np.diff(strata[ix]))+1):
        if len(s)>1:
            z=rg.permutation(s)
            moved[z]=h[np.roll(z,1)]
    groupid=feeds['feed_id'].to_numpy()
    hf=np.searchsorted(groupid,hist['feed_id'].to_numpy())
    offsets=np.r_[0,np.cumsum(np.bincount(np.searchsorted(groupid,rows['feed_id'].to_numpy()),minlength=len(feeds)))]
    hi=np.r_[0,np.cumsum(np.bincount(hf,minlength=len(feeds)))]
    cat=rows['category_id'].to_numpy(); f2=rows['f2'].to_numpy()
    common=[]; real=[]; placebo=[]; status_list=[]; cov=[]
    for ni in range(len(feeds)):
        a,b=offsets[ni:ni+2]; s=slice(a,b)
        ah,bh=hi[ni:ni+2]; sh=slice(ah,bh)
        local=f2[s]
        group,status,mult=enrich_group(local,candidate[s],cf[s])
        r=personalized(group,cat[s],h[sh],hcat[sh],freq,total)
        p=personalized(group,cat[s],moved[sh],hcat[sh],freq,total)
        hcov=float(np.mean(h[sh]>0)) if bh>ah else 0.
        cv=np.column_stack((local,np.maximum(0,local-.2),np.maximum(0,local-.5),np.maximum(0,local-.8),
            local==0,local==LOW,local==HIGH,(rankdata(local)-.5)/(b-a),np.log1p(mult),mult/(b-a),
            status==1,status==2,cf[s],np.log1p(freq[group]),np.full(b-a,hcov)))
        common.append(cv.astype(np.float32)); real.append(r); placebo.append(p); status_list.append(status)
        cov.append(hcov)
    return (np.vstack(common),np.vstack(real),np.vstack(placebo),np.concatenate(status_list),
            np.asarray(cov), offsets, {'known_group_count':int((freq>0).sum()),'usable_dictionary_ids':int(total),
                                     'history_known_fraction':float(len(usable)/max(1,len(h))),
                                     'history_placebo_actually_changed':float(np.mean(h[usable]!=moved[usable])) if len(usable) else 0,
                                     'confidence_threshold':CONF})


def logits(base,x,anchored):
    mask=base['fit']; f=base['feed'][mask]; y=base['y'][mask].astype(float)
    start=np.r_[0,np.flatnonzero(np.diff(f))+1]
    n=np.diff(np.r_[start,len(f)])
    y=y/np.repeat(np.add.reduceat(y,start),n)
    xfit=x[mask]
    mean=xfit.mean(0,dtype=float)
    sd=xfit.std(0,dtype=float).clip(.08)
    train=((xfit-mean)/sd).astype(float)
    s=base['size'].astype(float); q=(base['ranks']-.5)/s
    initial=np.log(q)-np.log1p(-q)
    if anchored:
        train=np.column_stack((initial[mask],train))
    k=int(anchored)
    def cost(w):
        v=train@w
        ex=np.exp(v-np.repeat(np.maximum.reduceat(v,start),n))
        p=ex/np.repeat(np.add.reduceat(ex,start),n)
        return (-y@np.log(p.clip(1e-100))/len(start)+.01*(w[k:]@w[k:]),
                train.T@(p-y)/len(start)+np.r_[np.zeros(k),.02*w[k:]])
    result=minimize(cost,np.r_[np.full(k,.45),np.zeros(x.shape[1])],jac=True,method='L-BFGS-B',
                    bounds=([(.05,4.)] if anchored else [])+[(None,None)]*x.shape[1],options={'maxiter':120})
    assert result.success,result.message
    return ((x-mean)/sd)@result.x[k:]+(initial*result.x[0] if anchored else 0)


def pair_quality(y,margin,mask,offsets,which):
    full=[]; n_pairs=0
    for i in np.flatnonzero(which):
        a,b=offsets[i:i+2]
        use=mask[a:b]
        yy=y[a:b][use].astype(bool); ss=margin[a:b][use]
        p=int(yy.sum()); n=len(yy)-p
        if p and n:
            full.append((rankdata(ss)[yy].sum()-p*(p+1)/2)/(p*n))
            n_pairs+=p*n
    return {'feeds':len(full),'pairs':n_pairs,'prob_positive_over_negative':float(np.mean(full)) if full else None}


def main():
    if not BASE.exists(): prepare()
    with np.load(BASE) as b: base=dict(b)
    f=base['feed']; item=base['item']; y=base['y']; ts=base['t']
    cm,real,pseudo,status,hcov,offset,report=features(base)
    np.testing.assert_array_equal(offset[:-1],np.r_[0,1+np.flatnonzero(np.diff(f))])
    ranks={'current':base['ranks']}
    affinity={'real':real[:,5], 'placebo':pseudo[:,5]}
    frac=(base['ranks']-.5)/base['size']
    for direct in (False,True):
        for arm,z in [('scalar',None),('real',real),('placebo',pseudo)]:
            x=cm if z is None else np.column_stack((cm,z,z[:,5]*cm[:,7],z[:,5]*(frac if not direct else cm[:,0])))
            s=logits(base,x,not direct)
            k=('direct_' if direct else 'residual_')+arm
            ranks[k]=ordinal(f,item,s)
            del x
    scorer=official_scorer()
    for w,mask in [('early',(ts>FIT_END)&(ts<=TUNE_END)),('late',ts>TUNE_END)]:
        ix=mask[offset[:-1]]
        frame=pl.DataFrame({'feed_id':f[mask],'target':y[mask]})
        allscores={}
        details={}
        for name,s in ranks.items():
            _,v=per_feed_ndcg(f[mask],y[mask],s[mask])
            approved=scorer(frame.with_columns(pl.Series('score',s[mask],dtype=pl.Float32)))
            np.testing.assert_allclose(approved['ndcg'],v.mean(),atol=1e-12,rtol=0)
            allscores[name]=v
            details[name]={'ndcg':float(v.mean()),'top1_changed':int(((s[mask]==base['size'][mask])&(ranks['current'][mask]!=base['size'][mask])).sum())}
        sub={'feeds':int(ix.sum()),'coverage':{},'scores':details,'contrasts':{},'direct_pair_check':{}}
        for k,g in [('unknown',0),('direct_id',1),('slate_consensus',2)]:
            selected=mask&(status==g)
            sub['coverage'][k]={'candidates':int(selected.sum()),'positives':int(y[selected].sum()),
                                'share_of_candidates':float(selected.sum()/mask.sum())}
        for seg,group in [('all',np.ones(ix.sum(),bool)),('120plus',np.diff(offset)[ix]>=120),
                           ('under120',np.diff(offset)[ix]<120),('no_known_history',hcov[ix]==0),
                           ('some_known_history',hcov[ix]>0)]:
            if not group.any(): continue
            sub['contrasts'][seg]={}
            for left,right in [('residual_real','current'),('residual_real','residual_scalar'),
                               ('residual_real','residual_placebo'),('direct_real','direct_scalar'),('direct_real','direct_placebo')]:
                delta=(allscores[left]-allscores[right])[group]
                sub['contrasts'][seg][left+'_minus_'+right]={'delta':float(delta.mean()),'improved':int((delta>1e-12).sum()),
                            'degraded':int((delta< -1e-12).sum()),'feeds':len(delta)}
        for flags,scope in [('all',np.ones(len(f),bool)),('known_id',status==1),('new_from_consensus',status==2)]:
            sub['direct_pair_check'][flags]={k:pair_quality(y,z,scope,offset,ix) for k,z in affinity.items()}
        report[w]=sub
    (HERE/'rank.json').write_text(json.dumps(report,indent=2)+'\n')
    print({w:report[w]['contrasts']['all'] for w in ['early','late']},flush=True)


if __name__=='__main__':
    main()
