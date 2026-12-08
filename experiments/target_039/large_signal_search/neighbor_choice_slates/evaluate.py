"""Official replay, historical within-person choices, and candidates of similar baseline rank."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..choice_expert.evaluate import components, ranked_metrics, official_scorer, FIT_END,TUNE_END,calibration
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import depths,apply,HERE as EXACT
from ..exact_covisits.release.features import VAL
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-neighbor-choice-slates')
def paired_source():
    d=np.load(WORK/'hist.npz');s=d['scores'];sign=d['sign'];doc=d['doc']
    _,docidx=np.unique(doc,return_inverse=True)
    out={}
    for k,mask in {'all':np.ones(len(s),bool),'both_profile_arms_covered':(s[:,:,3].max(1)>0)&(s[:,:,5].max(1)>0),'strict':s[:,:,4].max(1)>0}.items():
        o={'pairs':int(mask.sum()),'buyers':len(np.unique(doc[mask]))}
        for tag,a in [('real',s[:,:,0]),('sham',s[:,:,1]),('wrong',s[:,:,2]),('real_minus_wrong',s[:,:,0]-s[:,:,2])]:
            win=(a[:,0]-a[:,1])*sign
            success=(win>0)+.5*(win==0)
            num=np.bincount(docidx[mask],weights=success[mask]);n=np.bincount(docidx[mask])
            o[tag]=dict(accuracy=float(success[mask].mean()),buyer_macro=float(np.mean(num[n>0]/n[n>0])),ties=int((win[mask]==0).sum()))
        out[k]=o
    return out
def adjacent(f,it,c,y,rb,raw):
    start,sz=components(f);idx=[];fidx=[]
    for j,(st,n) in enumerate(zip(start,sz)):
        done=[]
        for a in np.flatnonzero(y[st:st+n]>0)+st:
            neg=np.flatnonzero((y[st:st+n]==0)&(c[st:st+n]==c[a]))+st
            if not len(neg):continue
            nearby=abs(rb[neg]-rb[a]);b=neg[np.lexsort((it[neg],nearby))[0]]
            if abs(rb[b]-rb[a])<=max(3,np.ceil(n/10)):done.append((a,b))
        if done:
            idx.extend(done);fidx.extend([j]*len(done))
    ix=np.array(idx);jj=np.array(fidx);cvg=np.asarray(raw['coverage']);wrong=np.asarray(raw['wrong_coverage'])
    sets={'all':np.ones(len(ix),bool),'joint':(cvg[ix].sum(1)>0)&(wrong[ix].sum(1)>0)}
    result={}
    for name,m in sets.items():
        a,b=ix[m].T;dct={}
        for tag,k in [('real','real'),('sham','sham'),('wrong','wrong'),('real_minus_wrong','contrast')]:
            s=raw[k];delta=s[a]-s[b]
            accuracy=(delta>0)+.5*(delta==0);num=np.bincount(jj[m],weights=accuracy);n=np.bincount(jj[m])
            dct[tag]=float(np.mean(num[n>0]/n[n>0]))
        result[name]=dict(feeds=len(np.unique(jj[m])),pairs=int(m.sum()),accuracy_per_feed=dct)
    return result
def main():
    src=paired_source();d=pl.read_parquet(WORK/'val.parquet')
    raw,fit,_,models,_=baselines();k,old,new=arrays('val')
    keys=['feed_id','item_id'];basekeys=raw.select(keys)
    assert d.select(keys).cast(basekeys.schema).equals(basekeys) and k.cast(basekeys.schema).equals(basekeys)
    cat=pl.read_parquet(str(VAL/'*.parquet'),columns=keys+['category_id']).explode('item_id','category_id').sort(keys)
    assert cat.select(keys).cast(basekeys.schema).equals(basekeys)
    cats=cat['category_id'].to_numpy()
    f,it,y,t=(raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp'])
    base=apply(models['choice_release'],old,new,f,json.loads((EXACT/'submission.json').read_text())['calibration'])
    st,n=components(f)
    signals={k:d[k].to_numpy() for k in ['real','sham','wrong','coverage','wrong_coverage','strict']}
    signals['contrast']=signals['real']-signals['wrong']
    scores={'base':base};w={}
    for tag in ['real','sham','wrong','contrast']:
        scores[tag],w[tag]=calibration(base,signals[tag],y,f,fit,st,n)
    waves={}
    for name,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy,cc=f[mask],it[mask],y[mask],cats[mask]
        a,sz=components(ff)
        rr=depths(base[mask],ff,ii,yy)
        nd={};ranks={};tops={}
        for k,s in scores.items():
            v=s[mask]
            nd[k],tops[k]=ranked_metrics(v,ff,ii,yy);ranks[k]=depths(v,ff,ii,yy)
            np.testing.assert_allclose(official_scorer()(pl.DataFrame(dict(feed_id=ff,target=yy,score=v)))['ndcg'],nd[k].mean(),rtol=0,atol=1e-12)
        def cmp(k,ref):
            rk,br=ranks[k],ranks[ref];delta=nd[k]-nd[ref]
            return dict(ndcg=float(nd[k].mean()),delta=float(delta.mean()),first_fixed=int(((yy[tops[k]]>0)&(yy[tops[ref]]==0)).sum()),first_lost=int(((yy[tops[k]]==0)&(yy[tops[ref]]>0)).sum()),
                        improved=int((delta>1e-12).sum()),worsened=int((delta< -1e-12).sum()),deep_to_10=int(((br>30)&(rk<=10)&(yy>0)).sum()),top10_to_deep=int(((br<=10)&(rk>30)&(yy>0)).sum()),deep_to_30=int(((br>30)&(rk<=30)&(yy>0)).sum()),top30_to_deep=int(((br<=30)&(rk>30)&(yy>0)).sum()))
        sig={k:s[mask] for k,s in signals.items()}
        coverage={}
        for key in ['coverage','wrong_coverage','strict']:
            s=sig[key]>0
            coverage[key]={'rows':int(s.sum()),'positives':int(yy[s].sum()),'feeds':int(np.maximum.reduceat(s,a).sum()),'deep_positives':int((s&(yy>0)&(rr>30)).sum()),'median_witnesses_covered':float(np.median(sig[key][s]))}
        waves[name]=dict(feeds=len(a),candidates=len(ff),positives=int(yy.sum()),deep_positives=int(((yy>0)&(rr>30)).sum()),base=float(nd['base'].mean()),coverage=coverage,
            versus_base={k:cmp(k,'base') for k in scores if k!='base'},real_to_sham=cmp('real','sham'),real_to_wrong=cmp('real','wrong'),neighbors_near_baseline=adjacent(ff,ii,cc,yy,rr,sig))
    out=dict(source=src,fit_feeds=int(fit[st].sum()),weights=w,waves=waves)
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(src['all'],[(k,v['versus_base']['real'],v['real_to_wrong']) for k,v in waves.items()])
if __name__=='__main__':main()
