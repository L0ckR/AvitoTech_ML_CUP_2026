import json
import numpy as np
import polars as pl
from .stage import HERE,WORK,SOURCE,SUP
from ...organic_choices.evaluate import baselines
from ...exact_covisits.recent.release import apply,arrays,depths,HERE as COV
from ...choice_expert.evaluate import components,ranked_metrics,calibration,FIT_END,TUNE_END,official_scorer,BINS,transfer
from ...cross_category_audience.evaluate import combine

def residuals(z,fit,st,n):
    eligible=z['covered'];l=np.log1p(z['degree'].astype(float))
    direct=z['direct'].astype(float);peer=z['peer'][:,1].astype(float);pool=z['pool'].astype(float)
    # Condition on public content similarity and a degree-matched set of other items' past users.
    x=np.column_stack([np.ones(len(l)),direct,peer,pool,l,l*l,direct*direct,peer*peer,l*peer])
    use=fit&eligible
    xx=x[use];k=np.repeat(1./n,n)[use];scale=xx.std(0).clip(.01);scale[0]=1
    q=xx/scale
    lhs=(q.T*k)@q+np.diag(np.r_[0.,np.full(q.shape[1]-1,1e-5*k.sum())])
    values={};co={}
    for tag in ['real','sham']:
        raw=z[tag][:,1].astype(float)
        numerator=(q.T*k)@raw[use]
        beta=np.linalg.solve(lhs,numerator)/scale
        v=(raw-x@beta)*eligible
        values[tag]=v;co[tag]=beta.tolist()
    return values,co

def pairs(f,i,y,cat,sid,rank,degree,flag,sc):
    st,n=components(f);N=len(st);cols=['two_covered','two_covered_similar_degree','two_covered_same_fine','two_covered_no_covisits','two_covered_with_covisits']
    pairs={k:[] for k in cols}
    for a,nn in zip(st,n):
        z=np.arange(a,a+nn);p=z[(y[z]>0)&(degree[z]>0)];q=z[(y[z]==0)&(degree[z]>0)]
        if not len(p) or not len(q):continue
        h,j=np.meshgrid(p,q,indexing='ij');h=h.ravel();j=j.ravel()
        distance=abs(rank[h]-rank[j])
        dev=(cat[h]==cat[j])&(cat[h]>0)&(i[h]!=i[j])&(distance<=8)
        bits=(np.minimum(i[h],i[j]).astype('u8')*0x226ab42f+np.maximum(i[h],i[j]).astype('u8')*0x65ddf52b)%(2**32)
        for name,m in zip(cols,[dev,dev&(abs(np.log2(degree[h]/degree[j]))<=1),dev&(sid[h]>0)&(sid[h]==sid[j]),dev&~(flag[h]|flag[j]),dev&(flag[h]|flag[j])]):
            ix=np.flatnonzero(m)
            if len(ix):
                k=ix[np.lexsort((bits[ix],distance[ix]))[0]]
                pairs[name].append((h[k],j[k]))
    out={}
    for k,duels in pairs.items():
        h,j=np.asarray(duels,dtype='i8').reshape(-1,2).T
        row={}
        for name,s in sc.items():
            d=s[h]-s[j];row[name]=dict(wins=int((d>0).sum()),loss=int((d<0).sum()),ties=int((d==0).sum()),
                             accuracy=float(((d>0)+.5*(d==0)).mean()) if len(d) else None)
        out[k]=dict(feeds=len(h),models=row)
    return out

def main():
    z=np.load(WORK/'scored.npz');raw,fit,_,arch,_=baselines()
    f,i,y,t=[raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']]
    fit=np.asarray(fit);st,n=components(f)
    np.testing.assert_array_equal(f,np.repeat(np.load(SUP/'val/feed.npy'),np.load(SUP/'val/size.npy')))
    np.testing.assert_array_equal(y,np.load(SUP/'val/target.npy'));np.testing.assert_array_equal(i,np.load(SUP/'val/item.npy'))
    cat=np.load(SUP/'val/cat.npy');sid=np.load(SOURCE/'val-codes.npy')[np.load(SOURCE/'val-candidate.npy')]
    key,older,newer=arrays('val');assert key.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    base=apply(arch['choice_release'],older,newer,f,json.loads((COV/'submission.json').read_text())['calibration'])
    flag=older|newer;keep=z['covered'];d=z['degree'];peer=z['peer'][:,1];direct=z['direct']
    resid,coeff=residuals(z,fit,st,n)
    core=[keep.astype(float),np.log1p(d),direct*keep,z['pool'],peer]
    scores={'base':base};w={}
    scores['common'],w['common']=combine(base.astype(float),core,y,fit,f)
    for k,v in resid.items():
        scores[k],w[k]=calibration(base.astype(float),v,y,f,fit,st,n)
        scores['common_'+k],w['common_'+k]=combine(base.astype(float),[*core,v],y,fit,f)
    for k,v in [('real_minus_sham',z['real'][:,1]-z['sham'][:,1]),('real_minus_peer',z['real'][:,1]-peer),('sham_minus_peer',z['sham'][:,1]-peer)]:
        scores[k],w[k]=calibration(base.astype(float),v,y,f,fit,st,n)
    first=fit&(t<=np.median(t[st][fit[st]]));second=fit&~first
    half={}
    for k in ['real','sham']:
        half[k]={}
        for name,g in [('first',first),('second',second)]:
            _,half[k][name]=calibration(base.astype(float),resid[k],y,f,g,st,n)
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins'];waves={}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask];start,size=components(ff);nd={};top={};ranks={}
        for k,s in scores.items():
            p=s[mask];nd[k],top[k]=ranked_metrics(p,ff,ii,yy);ranks[k]=depths(p,ff,ii,yy)
            np.testing.assert_allclose(judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=p)))['ndcg'],nd[k].mean(),atol=1e-12,rtol=0)
        def contrast(a,b):
            df=nd[a]-nd[b];nt,ot=yy[top[a]],yy[top[b]];nr,old=ranks[a],ranks[b]
            return dict(ndcg=float(nd[a].mean()),delta=float(df.mean()),target_length_weighted=transfer(df,size,bins),
                    first_fixed=int(((nt>0)&(ot==0)).sum()),first_lost=int(((nt==0)&(ot>0)).sum()),
                    deep_to_first10=int(((yy>0)&(nr<=10)&(old>30)).sum()),first10_to_deep=int(((yy>0)&(nr>30)&(old<=10)).sum()))
        key_stats={}
        for tag,g in [('memory',keep[mask]),('memory_no_covisits',keep[mask]&~flag[mask]),('two_witnesses',d[mask]>=2)]:
            key_stats[tag]=dict(rows=int(g.sum()),feeds=int(np.logical_or.reduceat(g,start).sum()),positives=int(yy[g].sum()),deep_positives=int(((yy>0)&g&(ranks['base']>30)).sum()))
        diag={'base':base[mask],'direct':direct[mask],'real_memory':z['real'][mask,1],'sham_memory':z['sham'][mask,1],
              'peer_memory':peer[mask],'real_residual':resid['real'][mask],'sham_residual':resid['sham'][mask],
              'native_real_minus_sham':(z['real'][:,1]-z['sham'][:,1])[mask],
              'base_plus_real':scores['real'][mask],'base_plus_sham':scores['sham'][mask]}
        dp=pairs(ff,ii,yy,cat[mask],sid[mask],ranks['base'],d[mask],flag[mask],diag)
        contrasts={k:contrast(k,'base') for k in scores if k!='base'}
        contrasts.update(real_vs_sham=contrast('real','sham'),common_real_vs_common=contrast('common_real','common'),
              common_real_vs_common_sham=contrast('common_real','common_sham'),real_peer_vs_sham_peer=contrast('real_minus_peer','sham_minus_peer'))
        waves[wave]=dict(feeds=len(size),base=float(nd['base'].mean()),coverage=key_stats,pairs=dp,scores=contrasts)
        print(wave,contrasts['real'],contrasts['real_vs_sham'],key_stats['memory'],flush=True)
    result=dict(fit_feeds=int(np.unique(f[fit]).size),conditional_feature_projection=coeff,weights=w,half_weights=half,waves=waves)
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
