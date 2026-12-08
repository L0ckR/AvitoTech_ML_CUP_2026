"""Cross-category persistence of a recovered product group's daily hour profile."""
import json
import numpy as np
import polars as pl

from .build import HERE,WORK
from ..catalog_demand.source import INVENTORY,prepare
from ..equality_groups.rank import lookup
from ..market.graph import RAW_VAL
from ..choice_expert.evaluate import FIT_END,TUNE_END,ranked_metrics,official_scorer
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,HERE as RELEASE
from ..cross_category_audience.evaluate import combine
from .evaluate import matched_checks

GROUPS=367
DICTIONARY='/tmp/avito-f2-entity/refined.npz'

def first(x):
    a=np.asarray(x,dtype='f8')*(2*np.pi/86400)
    return np.column_stack((np.cos(a),np.sin(a)))

def cohort():
    rng=np.random.default_rng(66311)
    data=np.load(DICTIONARY);args=[data[k] for k in ('ids','group','confidence')]
    files=sorted(json.loads(INVENTORY.read_text()).values());roster=prepare(files)
    keys=roster['feed_id'].implode();all_rows=[]
    for path in files:
        z=pl.scan_parquet(path).select('feed_id','timestamp','category_id','item_id').filter(pl.col('feed_id').is_in(keys)).collect()
        sizes=z['item_id'].list.len().to_numpy().astype('i8');start=np.r_[0,sizes.cumsum()[:-1]]
        slots=start[:,None]+((np.arange(8)+rng.random((len(z),1)))*sizes[:,None]/8).astype(int)
        g=lookup(z['item_id'].explode().to_numpy()[slots.ravel()],*args)[0]
        cat=z['category_id'].explode().to_numpy()[slots.ravel()]
        ts=np.repeat(z['timestamp'].to_numpy(),8)
        keep=(g>0)&(cat>0)
        all_rows.append(np.column_stack((ts[keep],cat[keep],g[keep])).astype('i4'))
    a=np.vstack(all_rows)
    cutoff=int(np.quantile(roster['timestamp'].to_numpy(),.70))
    return a,cutoff,len(roster)

def profiles(a,mask):
    tm,cat,group=a[mask].T
    h=first(tm)
    day=tm//86400
    strata=(day-day.min())*64+cat
    denominator=np.bincount(strata).clip(1)
    for j in range(2):
        h[:,j]-=np.bincount(strata,weights=h[:,j])[strata]/denominator[strata]
    cell=(cat%2)*GROUPS+group
    n=np.bincount(cell,minlength=2*GROUPS).reshape(2,GROUPS)
    phase=np.stack([np.bincount(cell,weights=h[:,j],minlength=n.size).reshape(n.shape) for j in range(2)],axis=2)/(n[:,:,None]+100)
    return phase,n

def shuffled(v,n):
    out=v.copy()
    for j in [0,1]:
        ids=np.flatnonzero(n[j]);ids=ids[np.argsort(n[j,ids],kind='stable')]
        for b in np.array_split(ids,max(len(ids)//12,1)):
            out[j,b]=v[j,np.roll(b,6)]
    return out

def reproducible(early,late,ne,nl):
    result={}
    for arm,x in [('real',early),('control',shuffled(early,ne))]:
        dot=[];p=[];q=[]
        for c in (0,1):
            valid=(ne[c]>=100)&(nl[1-c]>=100)
            p.append(x[c,valid]);q.append(late[1-c,valid])
        p=np.vstack(p);q=np.vstack(q)
        norms=np.linalg.norm(p,axis=1)*np.linalg.norm(q,axis=1)
        result[arm]=dict(group_directions=len(p),mean_angle_agreement=float(np.mean((p*q).sum(1)/norms.clip(1e-10))),
            axis_correlations=[float(np.corrcoef(p[:,k],q[:,k])[0,1]) for k in [0,1]],
            relative_squared_error=float(np.sum((p-q)**2)/np.sum(q**2)))
    return result

def build_scores(group,hgroup,c,history,t,phase):
    # Current-slate category, clock time and different-category historical items all precede the target.
    p=phase[1-c%2,group]
    hs=phase[1-history%2,hgroup]
    profile=np.zeros((len(c),3),'f4')
    profile[:,0]=(p*first([t])).sum(1)
    for cat in np.unique(c):
        ix=np.flatnonzero((c==cat)&(group>0))
        if not len(ix):continue
        ok=(history!=cat)&(hgroup>0)
        hh=hgroup[ok];vh=hs[ok];ages=np.flatnonzero(ok)
        if not len(vh):continue
        for gid in np.unique(group[ix]):
            same=ix[group[ix]==gid];remaining=gid!=hh
            if not remaining.any():continue
            w=np.exp2(-ages[remaining]/48)
            v=w@vh[remaining]/w.sum()
            profile[same,1]=p[same[0]]@v
            profile[same,2]=-np.sum((p[same[0]]-v)**2)
    return profile

def rank(phases):
    data=np.load(DICTIONARY);args=[data[k] for k in ('ids','group','confidence')]
    cold=np.load('/tmp/avito-f2-entity/cold_val.npz')
    coldg=cold['label'][:,0];confidence=cold['prob'][:,0]
    def label(ids,ix):
        g=lookup(ids,*args)[0]
        good=(g==0)&(ix>=0)&(confidence[ix.clip(0)]>=.8)
        g[good]=coldg[ix[good]]
        return g
    raw,fit,_,basic,_=baselines();keys,old,recent=arrays('val')
    assert keys.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    f,i,y,ts=[raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    base=apply(basic['choice_release'],old,recent,f,json.loads((RELEASE/'submission.json').read_text())['calibration'])
    candidate=['item_id','category_id','item_id__embedding_idx']
    history=['history__'+k for k in candidate]
    df=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id','timestamp',*candidate,*history]).sort('feed_id')
    rows=df.select('feed_id',*candidate).explode(candidate).sort('feed_id','item_id')
    assert rows.select('feed_id','item_id').equals(raw.select('feed_id','item_id'))
    h=df.select(*history).filter(pl.col(history[0]).list.len()>0).explode(history)
    c=rows[candidate[1]].to_numpy();g=label(i,rows[candidate[2]].to_numpy())
    hc=h[history[1]].to_numpy();hg=label(h[history[0]].to_numpy(),h[history[2]].to_numpy())
    hid=h[history[0]].to_numpy()
    n=df['item_id'].list.len().to_numpy().astype('i8');nh=df[history[0]].list.len().to_numpy().astype('i8')
    feature={name:[] for name in phases};a=b=0;time=df['timestamp'].to_numpy()
    for j,(size,hs) in enumerate(zip(n,nh)):
        r=slice(a,a+size);s=slice(b,b+hs);distinct=np.unique(hid[s],return_index=True)[1];ix=np.sort(distinct[hid[s][distinct]>0])[:128]+b
        for name,phase in phases.items():feature[name].append(build_scores(g[r],hg[ix],c[r],hc[ix],time[j],phase))
        a+=size;b+=hs
    assert a==len(c) and b==len(hc)
    pred={'incumbent':base};weights={}
    for k,values in feature.items():
        X=np.vstack(values)
        for name,cols in [('clock',[0]),('personal',[1,2]),('both',[0,1,2])]:
            spec=k+'_'+name
            pred[spec],weights[spec]=combine(base.astype('f8'),list(X[:,cols].T),y,fit,f)
    waves={}
    for name,mask in [('early',(ts>FIT_END)&(ts<=TUNE_END)),('late',ts>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask];out={};sc={k:v[mask] for k,v in pred.items()}
        for k,v in sc.items():
            nd,top=ranked_metrics(v,ff,ii,yy)
            np.testing.assert_allclose(nd.mean(),official_scorer()(pl.DataFrame(dict(feed_id=ff,target=yy,score=v)))['ndcg'],atol=1e-12,rtol=0)
            if k=='incumbent':orig=nd;ot=top
            out[k]={'delta':float((nd-orig).mean()),'ndcg':float(nd.mean()),'top_fixed':int(((yy[top]>0)&(yy[ot]==0)).sum()), 'top_lost':int(((yy[top]==0)&(yy[ot]>0)).sum())}
        waves[name]=dict(models=out,known_candidate=int((g[mask]>0).sum()),known_positive=int(yy[g[mask]>0].sum()),
                         matched=matched_checks(ff,c[mask],g[mask]>0,yy,sc['incumbent'],sc))
    return {'weights':weights,'waves':waves}

def main():
    a,cut,buyers=cohort()
    early,ne=profiles(a,a[:,0]<=cut);late,nl=profiles(a,a[:,0]>cut)
    all_phase,n=profiles(a,np.ones(len(a),bool))
    diag=dict(buyers=buyers,known_slots=len(a),cutoff=cut,phase_check=reproducible(early,late,ne,nl))
    (HERE/'clock-source.json').write_text(json.dumps(diag,indent=2)+'\n')
    result=rank({'observed':all_phase,'shuffled':shuffled(all_phase,n)})
    (HERE/'clock-results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(diag, {w:{k:v['delta'] for k,v in d['models'].items()} for w,d in result['waves'].items()},flush=True)
if __name__=='__main__':main()
