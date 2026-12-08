"""Historical cross-category affinities between distinct recovered item groups."""
import json

import numpy as np
import polars as pl

from .build import HERE,WORK
from .group_clock import DICTIONARY,GROUPS,RAW_VAL,lookup,baselines,arrays,apply,RELEASE
from .evaluate import matched_checks
from ..catalog_demand.source import INVENTORY,prepare
from ..choice_expert.evaluate import FIT_END,TUNE_END,ranked_metrics,official_scorer
from ..cross_category_audience.evaluate import combine

NC=54

def sample(values, n, start, length, rng, draw=8):
    begin=np.r_[0,n.cumsum()[:-1]]+start
    loc=begin[:,None]+((np.arange(draw)+rng.random((len(n),1)))*length[:,None]/draw).astype('i8')
    loc=np.minimum(loc,max(len(values[0])-1,0))
    res=[v[loc].copy() for v in values]
    for v in res:v[length==0]=0
    return res

def add(counts,past,next_):
    obs,m1,m2=counts
    ag,ac=past;bg,bc=next_
    aa=ag[:,:,None];bb=bg[:,None,:];ca=ac[:,:,None];cb=bc[:,None,:]
    good=(aa>0)&(bb>0)&(aa!=bb)&(ca>0)&(cb>0)&(ca!=cb)
    row,j,k=np.where(good)
    a=ag[row,j];b=bg[row,k]
    cc=ac[row,j]*NC+bc[row,k]
    np.add.at(obs,(a,b),1)
    np.add.at(m1,(cc,a),1)
    np.add.at(m2,(cc,b),1)

def posterior(pack):
    obs,m1,m2=pack
    # Under independence, compare like category pairs before accumulating expected group flows.
    total=m1.sum(1)
    assert np.array_equal(total,m2.sum(1)) and obs.sum()==total.sum()
    exp=(m1.astype('f8')/total[:,None].clip(1)).T@m2.astype('f8')
    score=np.log((obs+8)/(exp+8)).clip(-3.5,3.5)
    np.fill_diagonal(score,0)
    score[0]=0;score[:,0]=0
    return score.astype('f4'),obs.sum(0),int(obs.sum())

def source():
    rng=np.random.default_rng(74119); d=np.load(DICTIONARY);args=[d[k] for k in ['ids','group','confidence']]
    files=sorted(json.loads(INVENTORY.read_text()).values());orig=prepare(files);keep=orig['feed_id'].implode()
    both=[[np.zeros((GROUPS,GROUPS),'i8'),*[np.zeros((NC*NC,GROUPS),'i8') for _ in range(2)]] for arm in range(2)]
    for j,path in enumerate(files):
        data=(pl.scan_parquet(path).select('feed_id','item_id','category_id','history__item_id','history__category_id')
              .filter(pl.col('feed_id').is_in(keep)).collect())
        hlen=data['history__item_id'].list.len().to_numpy().astype('i8');n=data['item_id'].list.len().to_numpy().astype('i8')
        # A null produced by exploding an empty history would shift subsequent absolute offsets.
        hist=data.filter(pl.col('history__item_id').list.len()>0)
        ch=[hist[k].explode().to_numpy().astype('i4') for k in ['history__item_id','history__category_id']]
        cf=[data[k].explode().to_numpy().astype('i4') for k in ['item_id','category_id']]
        assert len(ch[0])==hlen.sum() and len(cf[0])==n.sum()
        cut=(hlen+1)//2
        early=sample(ch,hlen,cut,hlen-cut,rng);recent=sample(ch,hlen,np.zeros_like(cut),cut,rng);offer=sample(cf,n,np.zeros_like(n),n,rng)
        group=lambda t:(lookup(t[0].ravel(),*args)[0].reshape(t[0].shape).astype('i4'),t[1])
        h=group(early);add(both[0],h,group(recent));add(both[1],h,group(offer))
    real,pop,nh=posterior(both[0]);supply,pops,ns=posterior(both[1])
    rand=np.arange(GROUPS);ix=np.argsort((pop+pops)[1:],kind='stable')+1
    for b in np.array_split(ix,31):rand[b]=np.roll(b,6)
    static=np.log1p(pop+pops).astype('f4')
    np.savez(WORK/'groupflow.npz',actions=real,supply=supply,shuffled=(real-supply)[rand][:,rand],static=static)
    info={'buyers':len(orig),'history_pairs':nh,'supply_pairs':ns,'groups_actions':int((pop>0).sum()),'groups_supply':int((pops>0).sum()),
          'observed_distinct_arcs_actions':int((both[0][0]>0).sum()),'observed_distinct_arcs_supply':int((both[1][0]>0).sum())}
    (HERE/'market-source.json').write_text(json.dumps(info,indent=2)+'\n')

def get_rows(rows,frame,history,lookup_):
    idx=rows['item_id__embedding_idx'].to_numpy();gc=lookup_(rows['item_id'].to_numpy(),idx)
    c=rows['category_id'].to_numpy();n=frame['item_id'].list.len().to_numpy().astype('i8')
    h=frame.select(*history).filter(pl.col(history[0]).list.len()>0).explode(history)
    lens=frame[history[0]].list.len().to_numpy().astype('i8')
    hid=h[history[0]].to_numpy();gh=lookup_(hid,h[history[2]].to_numpy());hc=h[history[1]].to_numpy()
    return n,lens,gc,c,hid,gh,hc

def estimate(group,cat,other,hcat,model):
    state=np.zeros((len(group),9),'f4')
    r=np.exp2(-np.arange(len(other))/48)
    for key in np.unique(group.astype('i4')*NC+cat):
        g,c=divmod(int(key),NC)
        if g<=0:continue
        where=np.flatnonzero((group==g)&(cat==c))
        state[where,0]=model['static'][g]
        known=(other>0)&(hcat!=c)
        matches=known&(other==g)
        state[where,1]=r[matches].sum()/r[known].sum().clip(.01)
        valid=known&~matches
        if not valid.any():continue
        v=other[valid];w=r[valid]/r[valid].sum()
        mats=np.column_stack([model[k][v,g] for k in ['actions','supply','shuffled']])
        state[where,2:5]=w@mats
        state[where,5:8]=np.quantile(mats,.85,axis=0,method='nearest')
        state[where,8]=1
    return state

def main():
    source()
    z=np.load(WORK/'groupflow.npz');model={k:z[k] for k in z.keys()}
    d=np.load(DICTIONARY);args=[d[k] for k in ['ids','group','confidence']]
    cold=np.load('/tmp/avito-f2-entity/cold_val.npz')
    coldg=cold['label'][:,0];conf=cold['prob'][:,0]
    def label(ids,ix):
        g=lookup(ids,*args)[0]
        ok=(g==0)&(ix>=0)&(conf[ix.clip(0)]>=.8);g[ok]=coldg[ix[ok]]
        return g
    raw,fit,_,scores,_=baselines();keys,old,rec=arrays('val')
    assert keys.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    f,i,y,t=[raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']]
    base=apply(scores['choice_release'],old,rec,f,json.loads((RELEASE/'submission.json').read_text())['calibration'])
    fields=['item_id','category_id','item_id__embedding_idx'];hs=['history__'+k for k in fields]
    frame=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id',*fields,*hs]).sort('feed_id')
    rows=frame.select('feed_id',*fields).explode(fields).sort('feed_id','item_id')
    assert rows.select('feed_id','item_id').equals(raw.select('feed_id','item_id'))
    n,lens,g,c,hid,hg,hc=get_rows(rows,frame,hs,label)
    a=b=0;features=[]
    for k,nh in zip(n,lens):
        pos=np.unique(hid[b:b+nh],return_index=True)[1];pos=np.sort(pos[hid[b:b+nh][pos]>0])[:128]+b
        features.append(estimate(g[a:a+k],c[a:a+k],hg[pos],hc[pos],model));a+=k;b+=nh
    X=np.vstack(features)
    np.save(WORK/'flows-val.npy',X)
    extra=X[:,[2,5]]-X[:,[3,6]];control=X[:,[4,7]]
    variants={'exact_market':X[:,:2],'actions':X[:,[2,5]],'offers':X[:,[3,6]],'action_minus_offers':extra,'shuffled':control,
              'exact_plus_action_minus_offers':np.column_stack((X[:,:2],extra)),'exact_plus_shuffled':np.column_stack((X[:,:2],control))}
    pred={'incumbent':base};wt={}
    for k,v in variants.items():pred[k],wt[k]=combine(base.astype('f8'),list(v.T),y,fit,f)
    results={}
    for label_,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask];out={};sc={k:v[mask] for k,v in pred.items()}
        for k,v in sc.items():
            nd,top=ranked_metrics(v,ff,ii,yy)
            np.testing.assert_allclose(nd.mean(),official_scorer()(pl.DataFrame(dict(feed_id=ff,target=yy,score=v)))['ndcg'],atol=1e-12,rtol=0)
            if k=='incumbent':orig=nd;ot=top
            out[k]={'delta':float((nd-orig).mean()),'ndcg':float(nd.mean()),'top_fixed':int(((yy[top]>0)&(yy[ot]==0)).sum()),'top_lost':int(((yy[top]==0)&(yy[ot]>0)).sum())}
        support=X[mask,8]>0
        results[label_]=dict(models=out,covered=int(support.sum()),covered_positive=int(yy[support].sum()),pairs=matched_checks(ff,c[mask],support,yy,sc['incumbent'],sc))
    (HERE/'market-results.json').write_text(json.dumps({'weights':wt,'waves':results},indent=2)+'\n')
    print({w:{k:v['delta'] for k,v in z['models'].items()} for w,z in results.items()})
if __name__=='__main__':main()
